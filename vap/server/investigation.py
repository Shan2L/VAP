"""Read-only investigation of a screened predecessor, anchored to file event IDs."""

import json
from statistics import median

from vap.analysis import attribution as ta
from vap.analysis.tuning_evidence import association, kernel_report
from vap.server import analysis, events


def _concurrency(db, target):
    """File-wide incidence by exact name, plus clipped union at the selected event."""
    samples = db.execute(
        "SELECT ts,dur,stream FROM events WHERE role='gpu' AND kind=? AND name=? AND dur>0 ORDER BY ts+dur",
        (target["kind"], target["name"]),
    ).fetchall()
    if not samples:
        raise ValueError("No positive-duration samples")
    result = dict(
        count=len(samples),
        median_us=round(median(s["dur"] for s in samples), 3),
        overlapping=None,
        overlap_us=None,
        concurrent=[],
    )
    missing, devices = db.execute(
        "SELECT max(stream IS NULL),count(DISTINCT coalesce(device,'?')) FROM events WHERE role='gpu'"
    ).fetchone()
    if devices > 1 or missing:
        result["coverage"] = "multiple_devices" if devices > 1 else "missing_stream"
        return result
    result["coverage"] = "recorded_streams"
    # By increasing sample end, admit intervals with start < end. Only the two
    # largest ends on distinct streams are needed to exclude the sample stream.
    spans = iter(
        db.execute(
            "SELECT ts,ts+dur,stream FROM events WHERE role='gpu' AND dur>0 ORDER BY ts,event_id"
        )
    )
    current = next(spans, None)
    latest = runner_up = (float("-inf"), None)
    count = 0
    for ts, dur, stream in samples:
        while current is not None and current[0] < ts + dur:
            _, end, other = current
            if end > latest[0]:
                if latest[1] != other:
                    runner_up = latest
                latest = (end, other)
            elif other != latest[1] and end > runner_up[0]:
                runner_up = (end, other)
            current = next(spans, None)
        count += (runner_up if stream == latest[1] else latest)[0] > ts
    result["overlapping"] = count
    start = target["ts"]
    stop = start + target["dur"]
    edge = start
    covered = 0
    for eid, name, stream, left, right in db.execute(
        """SELECT event_id,name,stream,ts,ts+dur FROM events
        WHERE role='gpu' AND stream!=? AND dur>0 AND ts<? AND ts+dur>? ORDER BY ts,event_id""",
        (target["stream"], stop, start),
    ):
        right = min(stop, right)
        covered += max(0, right - max(edge, left))
        edge = max(edge, right)
        if len(result["concurrent"]) < 4:
            result["concurrent"].append(
                dict(event_id=eid, name=name[:180], stream=stream)
            )
    result["overlap_us"] = round(covered, 4)
    return result


def _geometry(db, event):
    raw = db.execute(
        "SELECT geometry FROM events WHERE event_id=?", (event["event_id"],)
    ).fetchone()[0]
    return json.loads(raw) if raw else {}


def _member(db, rank, eid, comm_id, expected):
    gpu = events._one(db, "role='gpu' AND event_id=?", (eid,))
    if not gpu or gpu["name"] != expected or len(expected) >= 4096 or gpu["dur"] <= 0:
        raise ValueError("Cannot verify full kernel name and event ID")
    d = events._detail(db, gpu)
    launch = d["launch"]
    params = _geometry(db, gpu)
    source = {k: "gpu" for k in params}
    if launch and d["fanout"] == 1 and "graph" not in launch["name"].lower():
        for k, v in _geometry(db, launch).items():
            if k not in params:
                params[k] = v
                source[k] = "launch"

    def neighbor(e, previous):
        if not e:
            return None
        left, right = (e, gpu) if previous else (gpu, e)
        return dict(
            event_id=e["event_id"],
            name=e["name"][:240],
            duration_us=round(e["dur"], 3),
            gap_us=round(right["ts"] - left["ts"] - left["dur"], 3),
        )

    stats = _concurrency(db, gpu)
    ordered = stats["coverage"] != "multiple_devices"
    return dict(
        rank=rank,
        event_id=eid,
        stream=gpu["stream"],
        duration_us=round(gpu["dur"], 3),
        previous=neighbor(d["previous"], True) if ordered else None,
        following=neighbor(d["next"], False) if ordered else None,
        communication_id=comm_id,
        immediate=bool(ordered and d["next"] and d["next"]["event_id"] == comm_id),
        launch=launch["name"][:160] if launch else None,
        launch_match=d["launch_match"],
        fanout=d["fanout"],
        cpu_match=d["cpu_match"],
        cpu_kind=d["cpu"]["kind"] if d["cpu"] else None,
        geometry=params,
        geometry_source=source,
        **stats,
    )


def _checks(rows, direct=False):
    def ratio(key):
        values = [r[key] for r in rows]
        return round(max(values) / min(values), 3) if min(values) > 0 else None

    def status(key):
        values = [r["geometry"][key] for r in rows if key in r["geometry"]]
        if not values:
            return "missing"
        if any(x != values[0] for x in values):
            return "different"
        return "equal" if len(values) == len(rows) else "partial"

    fields = {key: status(key) for key in ("grid", "block", "shared memory")}
    tests = []
    if "different" in fields.values():
        tests.append("核对各 Rank 的分片大小、实际 token 数和启动配置差异。")
    if any(r["overlapping"] for r in rows):
        tests.append("固定输入，按跨流重叠情况分组复测，核对资源竞争。")
    if any(r["overlapping"] is None for r in rows):
        tests.append("补采带设备与 Stream 标识的完整 GPU 轨迹。")
    tests.append(
        "记录各 Rank 的输入形状、步长和单个 Kernel 的 grid、block，固定工作量重放。"
    )
    tests.append("交换 Rank 与物理 GPU 的映射，观察慢点跟随 Rank 还是设备。")
    if all(r["overlapping"] == 0 for r in rows):
        evidence = f"全文件 {sum(r['count'] for r in rows)} 次同名事件均未见跨流重叠，优先核对工作量和设备映射。"
    elif any(r["overlap_us"] is None for r in rows):
        evidence = "跨流记录不完整，暂时无法判断并发影响。"
    elif any(r["concurrent"] for r in rows):
        evidence = "峰值步存在同时运行的其他流。需在控制工作量后核查是否有资源竞争。"
    else:
        evidence = "峰值步未见跨流重叠，但其他同名事件存在重叠。"
    if direct:
        evidence = evidence.replace("峰值步", "所选调用")
    return dict(
        observation=evidence,
        peak_ratio=ratio("duration_us") if len(rows) > 1 else None,
        median_ratio=ratio("median_us") if len(rows) > 1 else None,
        geometry=fields,
        next_tests=tests,
        root_cause=None,
        limits="同名不保证工作量相同。仅统计文件内可见 GPU 活动，同流相邻不能证明因果，通信时长差不等于可节省时间。",
    )


def _trace_call(timeline, rank, event_id):
    """Resolve a single representative-step call from the cached graph only."""
    graph = timeline.get("critical") or {}
    edges = graph.get("edges", [])
    hits = [
        (e, i, x)
        for e in edges
        if e["rank"] == rank
        for i, x in enumerate(e["events"])
        if x[0] == event_id and x[2] != "comm"
    ]
    if len(hits) != 1:
        raise ValueError("Select one compute event in the representative step")
    origin, slot, call = hits[0]

    def slots(e):
        return [i for i, x in enumerate(e["events"]) if x[1:3] == call[1:3]]

    left = slots(origin)
    ordinal = left.index(slot)
    node = graph["nodes"][origin["dst"]]
    candidates = {}
    for i in node["incoming"]:
        edge = edges[i]
        if edge["src"] == origin["src"] and slots(edge):
            candidates.setdefault(edge["rank"], []).append(edge)
    peers = {rank: event_id}
    comm = {rank: origin.get("comm")}
    if len(candidates[rank]) == 1:
        for r, lanes in candidates.items():
            if len(lanes) != 1:
                continue
            edge = lanes[0]
            right = slots(edge)
            if len(left) == len(right):
                peers[r] = edge["events"][right[ordinal]][0]
                comm[r] = edge.get("comm")
    return graph["names"][call[1]], peers, comm, node


def investigate_kernel(args):
    """Resolve peers from the retained comparison, never from client-supplied paths."""
    if not isinstance(args, dict) or not isinstance(args.get("phase"), str):
        raise ValueError("Specify a phase")
    run, profile = events._profile({"run": args.get("run_dir")})
    rank = analysis.bounded_int_arg(args, "rank", None, 0, 2**31 - 1)
    event_id = analysis.bounded_int_arg(args, "event_id", None, 0, 2**53 - 1)
    if rank is None or event_id is None:
        raise ValueError("Specify rank and event_id")
    path = run / "attribution" / "attribution.json"
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Run compare_runs or analyze_layer_overlap first")
    with events._LOCK:
        files, timeline, signature = events._sources(profile, args.get("version"))
        cached = json.loads(path.read_text(encoding="utf-8"))
        meta = cached.get("meta", {})
        if (
            cached.get("schema_version") != ta.SCHEMA_VERSION
            or meta.get("trace_signature") != signature
            or meta.get("timeline") != timeline
            or meta.get("run_dir") != run.name
        ):
            raise ValueError("Stale attribution. Re-run comparison")
        phase = cached["phases"].get(args["phase"], {})
        scan = phase.get("diagnostics", {})
        hits = [
            r
            for r in scan.get("items", []) + scan.get("additional", [])
            if r["kind"] == "predecessor"
            and r["source"]["rank"] == rank
            and r["source"]["event_id"] == event_id
        ]
        step = phase.get("token_timeline") or {}
        tracks = step.get("ranks", [])
        direct = args.get("scope") == "representative"
        if direct:
            label, peers, comm, node = _trace_call(step, rank, event_id)
            details = dict(
                dim="tp" if node.get("op") else "gpu",
                op=node.get("op", "end"),
                ordinal=node.get("ordinal", 0),
                inferred=node.get("inferred", False),
            )
        else:
            if len(hits) != 1:
                raise ValueError(
                    "Select the peak source of one same-stream predecessor signal"
                )
            hit = hits[0]
            details = hit["details"]
            label = hit["source"]["name"]
            comm = {r: e for r, e, _ in details["events"]}
            peers = {r: e for r, e, _ in details["predecessors"]}
            if peers.get(rank) != event_id or set(comm) != set(peers) or len(peers) < 2:
                raise ValueError("Incomplete predecessor group")
        name = None
        rows = []
        seen = set()
        for r, eid in sorted(peers.items()):
            matches = [t["file_index"] for t in tracks if t["rank"] == r]
            if (
                len(matches) != 1
                or type(matches[0]) is not int
                or not 0 <= matches[0] < len(files)
                or matches[0] in seen
            ):
                raise ValueError("No unique rank trace for this communication group")
            idx = matches[0]
            seen.add(idx)
            db = events._index(files[idx], tuple(signature[idx]))
            # Diagnostic labels are clipped to 256 chars, so compare full names
            # from source events before computing a same-name distribution.
            if name is None:
                first = events._one(db, "role='gpu' AND event_id=?", (eid,))
                if not first or first["name"][: 512 if direct else 256] != label:
                    raise ValueError("Cannot verify predecessor source")
                name = first["name"]
            rows.append(_member(db, r, eid, comm[r], name))
        events._sources(profile, analysis.trace_version(signature))
    tuning = kernel_report(run, signature, name, peers, meta.get("topology"))
    estimates = {
        k: dict(row, tuning=association(row, tuning))
        for k, row in details.get("impact", {}).items()
    }
    return dict(
        run=run.name,
        phase=args["phase"],
        name=name,
        rank=rank,
        step=step["sample_index"] + 1 if direct else hit["step"],
        hits=None if direct else hit["hits"],
        steps=step["median_of"] if direct else scan["steps"],
        collective={k: details[k] for k in ("op", "dim", "ordinal", "inferred")},
        autotune=tuning,
        impact=estimates,
        **_checks(rows, direct),
        members=rows,
    )
