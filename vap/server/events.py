"""Rank-local event search and launch attribution for the analysis workspace."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from vap.analysis import attribution as ta
from vap.postprocess.json_trace import iter_trace_events
from vap.postprocess.trace import find_merged_trace
from vap.server import analysis, settings

# Temporary SQLite databases are private to this process and deleted on close.
# Serialize builds to bound concurrent gzip decoding and temporary disk usage.
_LOCK = threading.Lock()
_CACHE: OrderedDict[tuple, sqlite3.Connection] = OrderedDict()
_PAGE = 32
_MAX_LANE_EVENTS = 4000
_MAX_LANE_KERNELS = 40
_FIELDS = "event_id,name,kind,ts,dur,pid,tid,stream,corr,external"


def _number(v: Any) -> bool:
    return type(v) in (int, float) and abs(v) < 1e20 and math.isfinite(v)


def _id(v: Any) -> str | None:
    return str(v)[:128] if type(v) in (str, int) and v != "" else None


def _geometry(args):
    # Retain only bounded, numeric launch fields. Never index arbitrary args.
    result = {}
    for key in ("grid", "block", "shared memory"):
        value = args.get(key)
        dims = value if isinstance(value, list) else [value]
        if 1 <= len(dims) <= 3 and all(
            type(x) is int and 0 <= x <= 2**53 - 1 for x in dims
        ):
            result[key] = value
    return json.dumps(result) if result else None


def _rows(path: Path):
    for idx, e in enumerate(iter_trace_events(path)):
        ts, dur = e.get("ts"), e.get("dur")
        if e.get("ph") != "X" or not _number(ts) or not _number(dur) or dur < 0:
            continue
        kind = e.get("cat")
        if not isinstance(kind, str):
            continue
        args = e["args"] if isinstance(e.get("args"), dict) else {}
        name = str(e.get("name", ""))[:4096]
        if kind in ta.GPU_EVENT_CATEGORIES:
            role = "gpu"
        elif kind in ta.LAUNCH_CATEGORIES:
            if not any(word in name.lower() for word in ("launch", "memcpy", "memset")):
                continue
            role = "launch"
        elif kind in ("cpu_op", "user_annotation"):
            role = "cpu"
        else:
            continue
        yield (
            idx,
            name,
            kind,
            ts,
            dur,
            _id(e.get("pid")),
            _id(e.get("tid")),
            _id(args.get("stream", e.get("tid"))) if role == "gpu" else None,
            _id(args.get("correlation")),
            _id(args.get("External id")),
            role,
            _id(args.get("device")) if role == "gpu" else None,
            _geometry(args) if role != "cpu" else None,
        )


def _index(path: Path, key: tuple) -> sqlite3.Connection:
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    while len(_CACHE) >= 4:
        _CACHE.popitem(last=False)[1].close()
    db = sqlite3.connect("", check_same_thread=False)
    db.row_factory = sqlite3.Row
    try:
        db.executescript("""
          PRAGMA cache_size=-8192;
          CREATE TABLE events(event_id INTEGER PRIMARY KEY,name TEXT,kind TEXT,
              ts REAL,dur REAL,pid TEXT,tid TEXT,stream TEXT,corr TEXT,external TEXT,role TEXT,device TEXT,geometry TEXT);
        """)
        db.executemany(
            "INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", _rows(path)
        )
        db.executescript("""
          CREATE INDEX by_time ON events(role,ts,event_id);
          CREATE INDEX by_stream ON events(role,stream,ts,event_id);
          CREATE INDEX by_corr ON events(role,corr,ts,event_id);
          CREATE INDEX by_op ON events(role,pid,tid,external);
          CREATE INDEX by_thread ON events(role,pid,tid,ts);
        """)
    except BaseException:
        db.close()
        raise
    _CACHE[key] = db
    return db


def _fetch(db, where, args, limit=1, order="ts,event_id", offset=0):
    # SQL fragments are internal constants. Filter values always use placeholders.
    return [
        dict(row)
        for row in db.execute(
            f"SELECT {_FIELDS} FROM events WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
            (*args, limit, offset),
        )
    ]


def _one(db, *args, **kwargs):
    rows = _fetch(db, *args, **kwargs)
    return rows[0] if rows else None


def _cpu(db, launch):
    if launch["pid"] is None or launch["tid"] is None:
        return None, "missing_thread"
    clause = "role='cpu' AND pid=? AND tid=?"
    args = (launch["pid"], launch["tid"])
    if launch["external"] is not None:
        direct = _fetch(db, clause + " AND external=?", (*args, launch["external"]), 2)
        if len(direct) > 1:
            return None, "ambiguous_external"
        if direct:
            return direct[0], "external_id"
    # Containment is context only. Never infer a CPU op from a nearby timestamp.
    spans = _fetch(
        db,
        clause + " AND ts<=? AND ts+dur>=?",
        (*args, launch["ts"], launch["ts"] + launch["dur"]),
        2,
        "dur, event_id",
    )
    if len(spans) > 1 and spans[0]["dur"] == spans[1]["dur"]:
        return None, "ambiguous_containment"
    return (spans[0], "contained") if spans else (None, "missing")


def _detail(db, event):
    data = dict(
        gpu=event,
        launch=None,
        cpu=None,
        previous=None,
        next=None,
        launch_match="missing",
        cpu_match="missing",
        fanout=None,
    )
    if event["stream"] is not None:
        for name, op, order in (
            ("previous", "<", "ts DESC,event_id DESC"),
            ("next", ">", "ts,event_id"),
        ):
            data[name] = _one(
                db,
                f"role='gpu' AND stream=? AND (ts,event_id){op}(?,?)",
                (event["stream"], event["ts"], event["event_id"]),
                order=order,
            )
    corr = event["corr"]
    if corr is None:
        return data
    launches = _fetch(db, "role='launch' AND corr=?", (corr,), 2)
    if len(launches) != 1:
        data["launch_match"] = "ambiguous" if launches else "missing"
        return data
    launch = launches[0]
    data["launch"] = launch
    data["launch_match"] = "correlation"
    data["fanout"] = db.execute(
        "SELECT count(*) FROM events WHERE role='gpu' AND corr=?", (corr,)
    ).fetchone()[0]
    data["cpu"], data["cpu_match"] = _cpu(db, launch)
    return data


def _window(args):
    window = args.get("window_us")
    if window is not None and (
        not isinstance(window, list)
        or len(window) != 2
        or not all(map(_number, window))
        or window[0] >= window[1]
    ):
        raise ValueError("Expected an increasing time interval in microseconds")
    return window


def _lanes(db, args):
    """Longest GPU events of a window by stream, and complete kernel totals."""
    window = _window(args)
    if window is None:
        raise ValueError("A time interval is required")
    low, high = window
    names: dict[tuple[str, str], int] = {}

    def name_index(name, category):
        kind = ta.classify_kernel(name) if category == "kernel" else "memcpy"
        return names.setdefault((name, kind), len(names))

    where = "role='gpu' AND ts<? AND ts+dur>?"
    totals = db.execute(
        "SELECT name,kind,count(*) AS calls,sum(min(ts+dur,?)-max(ts,?)) AS us "
        f"FROM events WHERE {where} GROUP BY name,kind ORDER BY us DESC",
        (high, low, high, low),
    ).fetchall()
    rows = db.execute(
        f"SELECT event_id,name,kind,ts,dur,stream FROM events WHERE {where} "
        "ORDER BY dur DESC,event_id LIMIT ?",
        (high, low, _MAX_LANE_EVENTS),
    ).fetchall()
    kernels = [
        [name_index(row["name"], row["kind"]), row["calls"], round(row["us"], 3)]
        for row in totals[:_MAX_LANE_KERNELS]
    ]
    events = [
        [
            row["event_id"],
            name_index(row["name"], row["kind"]),
            row["stream"],
            round(row["ts"] - low, 3),
            round(row["dur"], 3),
        ]
        for row in rows
    ]
    return {
        "names": [list(key) for key in names],
        "events": events,
        "kernels": kernels,
        "kernel_names": len(totals),
        "total": sum(row["calls"] for row in totals),
    }


def _query(db, args):
    filters = ["role='gpu'"]
    params = []
    for field in ("stream", "corr", "search"):
        value = args.get(field)
        if value is None:
            continue
        if not isinstance(value, str) or len(value) > 256:
            raise ValueError(f"Invalid {field}")
        filters.append(
            "instr(lower(name),lower(?))>0" if field == "search" else field + "=?"
        )
        params.append(value)
    window = _window(args)
    if window is not None:
        filters.append("ts<? AND ts+dur>?")
        params.extend([window[1], window[0]])
    offset = analysis.bounded_int_arg(args, "offset", 0, 0, 2**31 - 1)
    if offset is None:
        raise ValueError("Invalid offset")
    where = " AND ".join(filters)
    event_id = analysis.bounded_int_arg(args, "event_id", None, 0, 2**53 - 1)
    event = None
    if event_id is not None:
        event = _one(db, "role='gpu' AND event_id=?", (event_id,))
        if not event:
            raise ValueError("GPU event not present in this trace")
        if "offset" not in args:
            # Locate the page within this filter, including graph replays. A
            # correlation ID alone cannot identify the selected GPU event.
            before = db.execute(
                f"SELECT count(*) FROM events WHERE {where} AND (ts,event_id)<(?,?)",
                (*params, event["ts"], event_id),
            ).fetchone()[0]
            offset = (before // _PAGE) * _PAGE
    rows = _fetch(db, where, params, _PAGE + 1, offset=offset)
    if event is None and rows:
        event = rows[0]
    return {
        "offset": offset,
        "rows": rows[:_PAGE],
        "more": len(rows) > _PAGE,
        "detail": _detail(db, event) if event else None,
    }


def _profile(args):
    """Resolve only a server-selected source file under the chosen run."""
    if (
        not isinstance(args, dict)
        or not isinstance(args.get("run"), str)
        or not args["run"].strip()
    ):
        raise ValueError("A run is required")
    run = analysis.resolve_run_dir(args["run"])
    profile = (run / "vllm-profile").resolve()
    if (
        not profile.is_dir()
        or not profile.is_relative_to(run)
        or run.parent != settings.LOGS_DIR.resolve()
    ):
        raise ValueError("Invalid run profile")

    return run, profile


def _sources(profile, version):
    files, timeline = ta.select_trace_files(profile)
    if any(not p.resolve().is_relative_to(profile) for p in files):
        raise ValueError("Trace outside the selected profile")
    signature = analysis.trace_signature(files)
    if version is not None and analysis.trace_version(signature) != version:
        raise RuntimeError(
            "Trace changed. Refresh the comparison before opening events."
        )
    return files, timeline, signature


def query_events(args: dict[str, Any]) -> dict[str, Any]:
    _, profile = _profile(args)

    def resolve():
        files, _, signature = _sources(profile, args.get("version") or "")
        index = analysis.bounded_int_arg(args, "file_index", None, 0, len(files) - 1)
        if index is None or not files:
            raise ValueError("Invalid trace index")
        return files[index], tuple(signature[index])

    with _LOCK:
        path, key = resolve()
        view = _lanes if args.get("view") == "lanes" else _query
        result = view(_index(path, key), args)
        resolve()
        return result


def trace_file(args: dict[str, Any]) -> Path:
    """The file to open in Perfetto: one rank, or all of them without file_index."""
    _, profile = _profile(args)
    if args.get("file_index") is None:
        path = find_merged_trace(profile)
        if path is None or not path.resolve().is_relative_to(profile):
            raise ValueError("这次实验没有合并的 Trace")
        return path
    files, _, _ = _sources(profile, args.get("version") or "")
    index = analysis.bounded_int_arg(args, "file_index", None, 0, len(files) - 1)
    if index is None or not files:
        raise ValueError("Invalid trace index")
    return files[index]
