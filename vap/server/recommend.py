"""Measured runs of a collection, compared for the recommendation page."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from vap.analysis import attribution as ta
from vap.analysis import goodput, hardware, recommend, run_facts
from vap.remote import machine
from vap.server import batch, batch_rows, settings
from vap.server.analysis import _place

_READ: dict[tuple[str, int], dict[str, Any]] = {}


def _run(run_dir: Path) -> dict[str, Any]:
    host, image, devices = _place(run_dir)
    info = ta.run_model_info(run_dir)
    return {
        "run": run_dir.name,
        "host": host,
        "image": image,
        "devices": devices,
        "topology": info["topology"],
        "gpus": ta.Topology(**info["topology"]).gpus if info["topology"] else None,
        "facts": run_facts.read(run_dir),
        "requests": goodput.read(run_dir),
        **{
            key: info[key]
            for key in (
                "model",
                "parallel",
                "concurrency",
                "bench",
                "workload",
                "deployment",
                "timing_source",
            )
        },
    }


def _load(path: Path) -> dict[str, Any]:
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _READ:
        _READ[key] = _run(path)
    return _READ[key]


def _collections() -> list[tuple[dict[str, Any], dict[str, Any]]]:
    rows = batch.answer({"action": "list"})["items"]
    return [(row, batch.answer({"action": "get", "id": row["id"]})) for row in rows]


def _measured(item: dict[str, Any]) -> tuple[list, list]:
    """The finished runs of a collection, and why others are missing."""
    runs, missing = [], []
    for number, row in enumerate(item["rows"], 1):
        for run in row["runs"]:
            # An extra run was only made for its trace.
            if run.get("extra") or run["status"] in ("pending", "running"):
                continue
            folder = settings.LOGS_DIR / Path(run.get("run") or "-").name
            if run["status"] != "done":
                missing.append(
                    {"run": f"第 {number} 条", "reason": run.get("error") or "没有跑完"}
                )
            elif not (folder / "config.json").is_file():
                missing.append(
                    {"run": f"第 {number} 条", "reason": "运行记录已经不在了"}
                )
            else:
                runs.append(_load(folder))
    return runs, missing


def _layouts(runs: list[dict[str, Any]]) -> list[str]:
    found = {r["parallel"]: r["gpus"] or 0 for r in runs if not recommend.usable(r)}
    return sorted(found, key=lambda name: (found[name], name))


def overview() -> dict[str, Any]:
    """What can be opened on the page."""
    items = [
        row | {"layouts": _layouts(_measured(item)[0])} for row, item in _collections()
    ]
    return {"items": items}


def _readable(name: str, differs: dict[str, Any]) -> dict[str, Any]:
    """The settings of a run, of which the records only keep digests."""
    try:
        config = json.loads(
            (settings.LOGS_DIR / name / "config.json").read_text("utf-8")
        )
    except (OSError, ValueError):
        return differs
    env = (config.get("container_cfg") or {}).get("env_vars") or {}
    deploy = config.get("vllm_deploy_cfg") or {}
    found = {}
    for key, value in differs.items():
        short = key.removeprefix("env.")
        if short != key:
            secret = value is not None and batch_rows.SECRET.search(short)
            found[key] = "已隐藏" if secret else env.get(short)
        elif key.startswith("-"):
            # An option without a value is a switch.
            found[key] = (
                deploy[key]
                if deploy.get(key) is not None
                else "开" if key in deploy else None
            )
        else:
            plain = key in (
                "image_name",
                "image_tag",
                "runner",
                "model",
                "host",
                "warm-up",
            )
            found[key] = value if plain or key.startswith("--") else "不同"
    return found


def _limit(args: dict[str, Any], key: str) -> float | None:
    value = args.get(key)
    if value in (None, ""):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("目标必须是数字")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("目标必须大于 0")
    return float(value)


def answer(args: dict[str, Any]) -> dict[str, Any]:
    if args.get("list") is True:
        return overview()
    goal = {key: _limit(args, key) for key in ("ttft_s", "tpot_ms", "gpus", "share")}
    if (goal["share"] or 0) > 1:
        raise ValueError("达标比例不能超过 100%")
    per_card = args.get("per_card") is True
    if not args.get("collection"):
        raise ValueError("请先选一个 Collection")
    item = batch.answer({"action": "get", "id": args["collection"]})
    runs, missing = _measured(item)
    result = recommend.build(runs, goal, per_card, args.get("map") is True)
    result["skipped"] = missing + result["skipped"]
    states = [run["status"] for row in item["rows"] for run in row["runs"]]
    result["collection"] = {
        **{key: item[key] for key in ("id", "name", "state")},
        "model": item["config"]["model_cfg"]["model_name"],
        "host": item["config"]["host"],
        "waiting": states.count("pending") + states.count("running"),
    }
    for group in result["groups"]:
        group["differs"] = _readable(group["points"][0]["runs"][0], group["differs"])
        for point in group["points"]:
            point["differs"] = _readable(point["runs"][0], point["differs"])
            profile = machine.state(group["host"], point["devices"])
            state = (
                hardware.of_run(profile, point["devices"], None, 0) if profile else None
            )
            point["faults"] = (
                [row["text"] for row in state["faults"]] if state else None
            )
    return result
