"""Collections: runs on one machine, executed one after another in the background."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from vap.analysis.parallel import layout
from vap.remote import ssh
from vap.server import batch_rows, machine_test, settings, state
from vap.server.artifacts import save_temp_config
from vap.server.machine_test import DEVICE

POLL_SECONDS = 1.0
MAX_FAILURES_IN_A_ROW = 3
# The configuration does not fit or vLLM refuses it. That says nothing about the machine.
_OWN_FAULT = re.compile(
    r"显存用完了。没有发现其他程序占用|before becoming ready：(ValueError|.*ValidationError)"
)
_LOCK = threading.RLock()
_worker: threading.Thread | None = None


# --- storage -----------------------------------------------------------------


def _folder() -> Path:
    return settings.LOGS_DIR.parent / "collections"


def _path(key: Any) -> Path:
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("Collection 编号无效")
    return _folder() / f"{key}.json"


def _read(key: Any) -> dict[str, Any]:
    try:
        return json.loads(_path(key).read_text("utf-8"))
    except FileNotFoundError:
        raise ValueError("找不到这个 Collection") from None


def _save(item: dict[str, Any]) -> None:
    path = _path(item["id"])
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    # The configuration may hold access tokens in its environment.
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    with os.fdopen(os.open(temporary, flags, 0o600), "w", encoding="utf-8") as sink:
        json.dump(item, sink, ensure_ascii=False)
    temporary.replace(path)


def _all() -> list[dict[str, Any]]:
    found = []
    for path in _folder().glob("*.json"):
        try:
            found.append(json.loads(path.read_text("utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(found, key=lambda c: c["created"], reverse=True)


# --- one run -----------------------------------------------------------------


def _reason(folder: Path) -> str:
    try:
        log = (folder / "vap_log.txt").read_text("utf-8", "replace")
    except OSError:
        return ""
    said = re.findall(r"实验失败：(.+)", log)
    text = re.sub(r"^RuntimeError: ", "", said[-1]) if said else ""
    if not re.search(r"\(code \d+\) before becoming ready$", text):
        return text[:600]
    # Wrong arguments end vLLM without a traceback, so only its own log has the cause.
    try:
        lines = (folder / "vllm_deploy.log").read_text("utf-8", "replace").splitlines()
    except OSError:
        return text[:600]
    cause = [line.split("error: ", 1)[1] for line in lines if "error: " in line]
    return (cause[-1] if cause else text)[:600]


def _trace(folder: Path) -> bool:
    return any(folder.glob("vllm-profile/*.trace.json*"))


def _timed(folder: Path) -> bool:
    """The benchmark had ended before the trace was captured."""
    try:
        log = (folder / "progress.log").read_text("utf-8", "replace")
    except OSError:
        return False
    return "Timed benchmark finished" in log


def verdict(folder: Path, traced: bool = False) -> dict[str, Any]:
    """Judge a finished run from its files. Failed requests are a failure, a missing
    trace is not."""
    if (folder / "stop").exists():
        return {"status": "stopped", "error": "已停止"}
    if (folder / "remote.json").exists():
        return {"status": "failed", "error": "和机器失去联系，这一次没有跑完"}
    reason = _reason(folder)
    try:
        ended = json.loads((folder / "state.json").read_text("utf-8"))
        measured = ended.get("ok") is True and not reason
        if traced and _timed(folder):
            measured = True
        bench = json.loads((folder / "vllm_bench.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {"status": "failed", "error": reason or "没有得到压测结果"}
    if not measured:
        return {"status": "failed", "error": reason or "运行没有正常结束"}
    asked, done = bench.get("num_prompts"), bench.get("completed", 0)
    missing = max(bench.get("failed") or 0, (asked or 0) - done)
    if missing or not done:
        first = next((e for e in bench.get("errors") or [] if e), "")
        text = f"{missing} 个请求失败" + (
            f"：{' '.join(first.split())[:300]}" if first else ""
        )
        return {"status": "failed", "error": text}
    found = {}
    if traced:
        complete = ended.get("ok") is True and not reason and _trace(folder)
        found = {"trace_state": "ready" if complete else "missing"}
        if not complete:
            found["trace_error"] = reason or "没有得到 Trace 文件"
    return found | {
        "status": "done",
        "tok_s": bench.get("output_throughput"),
        "ttft_ms": bench.get("median_ttft_ms"),
        "tpot_ms": bench.get("mean_tpot_ms"),
    }


def _busy(host: str) -> bool:
    return state.get_run_state_snapshot()["running"] or machine_test.running_on(host)


def _launch(config: dict[str, Any], wanted) -> str | None:
    """Start the run once the machine is free. None if it is no longer wanted."""
    while wanted():
        if not _busy(config["host"]):
            try:
                started = state.start_vap_run(save_temp_config(config))
                return Path(started["run_dir"]).name
            except RuntimeError:
                # Somebody else may have started a run in between.
                if not _busy(config["host"]):
                    raise
        time.sleep(POLL_SECONDS)
    return None


def _follow(name: str) -> None:
    while True:
        now = state.get_run_state_snapshot()
        if not now["running"] or Path(now["run_dir"] or "").name != name:
            return
        time.sleep(POLL_SECONDS)


# --- the queue ---------------------------------------------------------------


def _update(key: str, row_id: str, index: int, **values: Any) -> None:
    with _LOCK:
        item = _read(key)
        row = next((r for r in item["rows"] if r["id"] == row_id), None)
        if row:
            kept = {
                k: v for k, v in row["runs"][index].items() if k in ("trace", "extra")
            }
            row["runs"][index] = kept | values
            _save(item)


def _next() -> tuple[str, str, int, dict] | None:
    """Claim the next run, or end the worker in the same step."""
    global _worker
    with _LOCK:
        items = sorted(_all(), key=lambda c: c["queued"])
        waiting = [c for c in items if c["state"] == "running"]
        for item in waiting:
            if not any(
                r["status"] in ("pending", "running")
                for row in item["rows"]
                for r in row["runs"]
            ):
                item["state"] = "idle"
                _save(item)
        # A run that was under way before a restart is settled first.
        for status, among in (("running", items), ("pending", waiting)):
            for item in among:
                for row in item["rows"]:
                    for index, run in enumerate(row["runs"]):
                        if run["status"] == status:
                            row["runs"][index] = {**run, "status": "running"}
                            _save(item)
                            return item["id"], row["id"], index, run
        _worker = None
        return None


def _wanted(key: str) -> bool:
    with _LOCK:
        return _read(key)["state"] == "running"


def _execute(key: str, row_id: str, index: int, run: dict) -> None:
    name = run.get("run")
    if not name:
        with _LOCK:
            item = _read(key)
        row = next(r for r in item["rows"] if r["id"] == row_id)
        config = batch_rows.configure(
            item["config"],
            row,
            batch_rows.options(item["config"]),
            bool(run.get("trace")),
        )
        name = _launch(config, lambda: _wanted(key))
        if name is None:
            _update(key, row_id, index, status="pending")
            return
        _update(key, row_id, index, status="running", run=name)
    _follow(name)
    result = verdict(settings.LOGS_DIR / name, bool(run.get("trace")))
    _update(key, row_id, index, run=name, **result)
    _count(key, result["status"], row_id, index)


def _expected(item: dict[str, Any], row_id: str, index: int) -> bool:
    """A failure that the next configuration need not share. The repeats of this one do."""
    runs = next((r["runs"] for r in item["rows"] if r["id"] == row_id), [])
    before = any(run["status"] == "failed" for run in runs[:index])
    return not before and bool(
        _OWN_FAULT.search(runs[index].get("error") or "" if runs else "")
    )


def _count(key: str, status: str, row_id: str, index: int) -> None:
    with _LOCK:
        item = _read(key)
        if status == "failed" and _expected(item, row_id, index):
            return
        item["failures"] = item["failures"] + 1 if status == "failed" else 0
        if status == "stopped":
            item.update(state="paused", note="已停止当前这一次，后面的还没跑")
        elif item["failures"] >= MAX_FAILURES_IN_A_ROW and item["state"] == "running":
            item.update(
                state="paused", note=f"连续 {item['failures']} 次失败，已自动暂停"
            )
        _save(item)


def _work() -> None:
    while job := _next():
        key, row_id, index, run = job
        try:
            _execute(key, row_id, index, run)
        except Exception as exc:
            text = str(exc) or type(exc).__name__
            _update(key, row_id, index, status="failed", error=text[:600])
            _count(key, "failed", row_id, index)


def _wake() -> None:
    global _worker
    with _LOCK:
        if _worker is None:
            _worker = threading.Thread(target=_work, daemon=True)
            _worker.start()


def resume() -> None:
    """Continue the collections that were running when the server stopped."""
    with _LOCK:
        if any(
            c["state"] == "running"
            or any(run["status"] == "running" for r in c["rows"] for run in r["runs"])
            for c in _all()
        ):
            _wake()


# --- requests ----------------------------------------------------------------


def _base(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict) or not config.get("host"):
        raise ValueError("请先在环境配置里选好机器、模型和镜像")
    batch_rows.accept(config)
    if (config.get("distributed_cfg") or {}).get("enable"):
        raise ValueError("批量实验目前只支持单机")
    if not config["container_cfg"].get("devices"):
        raise ValueError("请先在环境配置里选好显卡")
    return config | {"host": ssh.resolve(config["host"])}


def _with_devices(config: dict[str, Any], devices: Any) -> dict[str, Any]:
    if devices is None:
        return config
    if (
        not isinstance(devices, list)
        or not 1 <= len(devices) <= 64
        or not all(isinstance(d, str) and DEVICE.fullmatch(d) for d in devices)
    ):
        raise ValueError("请至少选择一张显卡")
    box = config["container_cfg"] | {"devices": list(dict.fromkeys(devices))}
    return config | {"container_cfg": box}


def _target(body: dict[str, Any]) -> dict[str, Any]:
    """The configuration new rows are changes of."""
    with _LOCK:
        config = (
            _read(body["id"])["config"] if body.get("id") else _base(body.get("config"))
        )
    return _with_devices(config, body.get("devices"))


def _rows(body: dict[str, Any], known: dict) -> list[dict[str, Any]]:
    rows = body.get("rows")
    if not isinstance(rows, list) or not 1 <= len(rows) <= batch_rows.MAX_ROWS:
        raise ValueError(f"一次可以加 1 到 {batch_rows.MAX_ROWS} 条")
    return [batch_rows.tidy(r, known, f"第 {i} 条") for i, r in enumerate(rows, 1)]


def _runs(row: dict[str, Any]) -> list[dict[str, Any]]:
    """One trace is enough for all repeats."""
    runs = [{"status": "pending"} for _ in range(row["repeat"])]
    if row["trace"]:
        runs[0]["trace"] = True
    return runs


def _add_trace(row: dict[str, Any]) -> None:
    """Run a finished experiment once more, only to get its trace."""
    runs = row["runs"]
    if any(r["status"] in ("pending", "running") for r in runs):
        raise ValueError("这一条还没跑完")
    if any(r.get("trace_state") == "ready" for r in runs):
        raise ValueError("这一条已经有 Trace 了")
    if not any(r["status"] == "done" and not r.get("extra") for r in runs):
        raise ValueError("这一条还没有成功的结果，请先重跑")
    row["runs"] = [r for r in runs if not r.get("extra")]
    row["runs"].append({"status": "pending", "trace": True, "extra": True})


def _title(value: Any) -> str:
    name = " ".join(value.split())[:80] if isinstance(value, str) else ""
    if not name:
        raise ValueError("请给 Collection 起个名字")
    return name


def _summary(item: dict[str, Any]) -> dict[str, Any]:
    runs = [run["status"] for row in item["rows"] for run in row["runs"]]
    return {
        "id": item["id"],
        "name": item["name"],
        "created": item["created"],
        "state": item["state"],
        "model": item["config"]["model_cfg"]["model_name"],
        "host": item["config"]["host"],
        "rows": len(item["rows"]),
        "runs": len(runs),
        "done": runs.count("done"),
        "failed": runs.count("failed"),
    }


def _new(body: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex,
        "name": _title(body.get("name")),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "queued": time.time(),
        "state": "idle",
        "note": "",
        "config": config,
        "rows": [],
        "failures": 0,
    }


def _create(body: dict[str, Any]) -> dict[str, Any]:
    """A collection without experiments. They are added later."""
    config = _with_devices(_base(body.get("config")), body.get("devices"))
    item = _new(body, config)
    item["shared"] = batch_rows.shared(config, batch_rows.options(config))
    with _LOCK:
        _save(item)
    return item


def _discard(body: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        item = _read(body.get("id"))
        if any(
            run["status"] != "pending" for row in item["rows"] for run in row["runs"]
        ):
            raise ValueError("已经跑过实验的 Collection 不能删除")
        _path(item["id"]).unlink()
    return {"deleted": item["id"]}


def _layouts(body: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    cards = body.get("cards")
    if type(cards) is not int or not 1 <= cards <= 64:
        raise ValueError("卡数要填 1 到 64")
    model = batch_rows.shape(config)
    found = [
        plan for count in range(1, cards + 1) for plan in layout.every(count, model)
    ]
    return {
        "model": model,
        "layouts": [
            {"tp": p.tp, "pp": p.pp, "dp": p.dp, "ep": p.ep, "cards": p.cards}
            for p in found
        ],
    }


def _add(body: dict[str, Any]) -> dict[str, Any]:
    config = _target(body)
    known = batch_rows.options(config, fresh=True)
    rows = _rows(body, known)
    wrong = batch_rows.faults(config, rows, known)
    unsure = ""
    if not any(wrong):
        said = batch_rows.rehearse(config, rows, known)
        wrong, unsure = said["errors"], said["unsure"]
    if any(wrong):
        return {"errors": wrong}
    fresh = [{**row, "id": uuid.uuid4().hex[:12], "runs": _runs(row)} for row in rows]
    with _LOCK:
        if body.get("id"):
            item = _read(body["id"])
            item["config"] = config
        else:
            item = _new(body, config)
        item["rows"] += fresh
        item["shared"] = batch_rows.shared(config, known)
        _begin(item)
    return item | {"unsure": unsure}


def _begin(item: dict[str, Any]) -> None:
    if item.get("state") != "running":
        item.update(state="running", queued=time.time(), failures=0)
    item["note"] = ""
    _save(item)
    _wake()


def _change(body: dict[str, Any]) -> dict[str, Any]:
    action = body["action"]
    stop = None
    with _LOCK:
        item = _read(body.get("id"))
        rows = [r for r in item["rows"] if r["id"] == body.get("row")]
        if action in ("retry", "remove", "trace") and not rows:
            raise ValueError("找不到这一条")
        if action == "rename":
            item["name"] = _title(body.get("name"))
            _save(item)
        elif action == "start":
            _begin(item)
        elif action in ("pause", "stop"):
            if item["state"] != "running":
                raise ValueError("这个 Collection 没有在运行")
            item.update(state="paused", note="已暂停，后面的还没跑")
            _save(item)
            if action == "stop":
                stop = next(
                    (
                        run.get("run")
                        for row in item["rows"]
                        for run in row["runs"]
                        if run["status"] == "running"
                    ),
                    None,
                )
        elif action == "retry":
            for index, run in enumerate(rows[0]["runs"]):
                if run["status"] in ("failed", "stopped"):
                    kept = {k: v for k, v in run.items() if k in ("trace", "extra")}
                    rows[0]["runs"][index] = {"status": "pending", **kept}
            _begin(item)
        elif action == "trace":
            _add_trace(rows[0])
            _begin(item)
        elif action == "remove":
            if any(run["status"] != "pending" for run in rows[0]["runs"]):
                raise ValueError("已经跑过的实验不能移除")
            item["rows"].remove(rows[0])
            _save(item)
    if stop and Path(state.get_run_state_snapshot()["run_dir"] or "").name == stop:
        state.stop_vap_run()
    return item


def answer(body: dict[str, Any]) -> dict[str, Any]:
    try:
        return _answer(body)
    except ssh.Unreachable as exc:
        raise RuntimeError(str(exc)) from None


def _answer(body: dict[str, Any]) -> dict[str, Any]:
    action = body.get("action")
    if action == "list":
        with _LOCK:
            return {"items": [_summary(c) for c in _all()]}
    if action == "get":
        with _LOCK:
            return _read(body.get("id"))
    if action == "add":
        return _add(body)
    if action == "create":
        return _create(body)
    if action == "delete":
        return _discard(body)
    if action in ("rename", "start", "pause", "stop", "retry", "remove", "trace"):
        return _change(body)
    config = _target(body)
    if action == "layouts":
        return _layouts(body, config)
    known = batch_rows.options(config)
    if action == "options":
        locked = {part: sorted(names) for part, names in batch_rows.LOCKED.items()}
        return {
            "options": known,
            "locked": locked,
            "shared": batch_rows.shared(config, known),
        }
    if action == "check":
        return {"errors": batch_rows.faults(config, _rows(body, known), known)}
    if action == "import":
        found = batch_rows.load(body.get("text"), config, known)
        return found | {"errors": batch_rows.faults(config, found["rows"], known)}
    if action == "export":
        rows = _rows(body, known)
        return batch_rows.dump(str(body.get("name") or ""), config, rows, known)
    raise ValueError("未知操作")
