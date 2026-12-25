"""Best measured configuration for a goal, and what still has to be measured.

Runs are compared only inside one group: same model, machine and request shape. Other
settings may differ, because a collection varies them on purpose. A point is one layout with its settings on certain cards at one
concurrency. Nothing is interpolated between points.
"""

from __future__ import annotations

import json
from collections import defaultdict
from statistics import fmean
from typing import Any

from vap.analysis import choice_map, goodput, runtime

# Set by the layout or by the load of one point, not by the group.
POINT_SETTINGS = {
    "devices",
    "distributed_cfg",
    "-tp",
    "-pp",
    "-dp",
    "--tensor-parallel-size",
    "--pipeline-parallel-size",
    "--data-parallel-size",
    "--enable-expert-parallel",
}
POINT_WORKLOAD = {"--max-concurrency", "--num-prompts"}
METRICS = ("output_tok_s", "tpot_ms_mean", "ttft_ms_mean")
MIN_REPEATS = 2
# The share of requests whose latency is compared if the goal names none.
SHARE = 0.9


def usable(run: dict[str, Any]) -> str | None:
    """Why a run cannot take part, or None."""
    if not run.get("parallel") or not run.get("concurrency"):
        return "配置不完整"
    if not all(run["bench"].get(key) for key in METRICS):
        return "没有完整的压测结果"
    if run.get("timing_source") != "profiler_off":
        return "没有关闭 Profiler 的计时"
    return None


def _shape(run: dict[str, Any]) -> dict[str, Any]:
    workload = {k: v for k, v in run["workload"].items() if k not in POINT_WORKLOAD}
    return {"model": run["model"], "host": run["host"], **workload}


def _settings(run: dict[str, Any]) -> dict[str, Any]:
    settings = {k: v for k, v in run["deployment"].items() if k not in POINT_SETTINGS}
    # Which runner really ran matters more than whether it was asked for.
    settings["runner"] = run["facts"].get("runner") or settings.get("runner")
    return settings


def _differs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What sets each row apart from the others."""
    keys = sorted({key for row in rows for key in row})
    keys = [
        key for key in keys if any(row.get(key) != rows[0].get(key) for row in rows)
    ]
    return [{key: row.get(key) for key in keys} for row in rows]


def _blocked(run: dict[str, Any]) -> bool:
    return bool(
        {"kv_blocked", "preemptions"} & set(runtime.differences(run["facts"], {}))
    )


def _spread(values: list[float]) -> dict[str, float]:
    return {"mean": fmean(values), "min": min(values), "max": max(values)}


def _point(runs: list[dict[str, Any]], goal: dict[str, float | None]) -> dict[str, Any]:
    """Repeats of one configuration. When only some of them had a full KV cache,
    those are no repeats of the others."""
    blocked = [run for run in runs if _blocked(run)]
    dropped = blocked if 0 < len(blocked) < len(runs) else []
    kept = [run for run in runs if run not in dropped]
    first = kept[0]
    values = {key: _spread([run["bench"][key] for run in kept]) for key in METRICS}
    good = None
    slowest = {"ttft_ms": values["ttft_ms_mean"], "tpot_ms": values["tpot_ms_mean"]}
    if all(run.get("requests") for run in kept):
        share, data = goal.get("share") or SHARE, [run["requests"] for run in kept]
        slowest = {
            "ttft_ms": _spread(
                [1000 * goodput.quantile(rows, 0, share) for rows in data]
            ),
            "tpot_ms": _spread([goodput.quantile(rows, 1, share) for rows in data]),
        }
        limits = goal.get("ttft_s"), goal.get("tpot_ms")
        scores = [goodput.score(run["requests"], *limits) for run in kept]
        good = {key: _spread([row[key] for row in scores]) for key in scores[0]}
    return {
        "parallel": first["parallel"],
        "gpus": first["gpus"],
        "devices": first["devices"],
        "concurrency": first["concurrency"],
        "runs": [run["run"] for run in kept],
        "dropped": [run["run"] for run in dropped],
        "kv_full": bool(blocked) and not dropped,
        "goodput": good,
        **slowest,
        **values,
    }


def _rate(point: dict[str, Any], per_card: bool) -> dict[str, float]:
    """What is compared: only answers within the limits, if every request is known."""
    share = point["gpus"] if per_card else 1
    speed = point["goodput"]["tok_s"] if point["goodput"] else point["output_tok_s"]
    return {key: value / share for key, value in speed.items()}


def _versus(point: dict[str, Any], points: list[dict[str, Any]]) -> dict | None:
    """Speed per card against the best smaller layout. Several copies of that one
    would scale linearly, so more than 1 beats them."""
    smaller = [
        other
        for other in points
        if other["gpus"] < point["gpus"] and point["gpus"] % other["gpus"] == 0
    ]
    if not smaller or not point["meets"]:
        return None
    able = [
        other for other in smaller if other["meets"] and _rate(other, True)["mean"] > 0
    ]
    if not able:
        return {"ratio": None}
    best = max(able, key=lambda other: _rate(other, True)["mean"])
    return {
        "ratio": _rate(point, True)["mean"] / _rate(best, True)["mean"],
        "parallel": best["parallel"],
        "concurrency": best["concurrency"],
    }


def _aims(point: dict[str, Any], per_card: bool) -> list[dict[str, float]]:
    """Throughput and both latencies, each so that more is better."""
    waits = (point["ttft_ms"], point["tpot_ms"])
    return [
        _rate(point, per_card),
        *({"mean": -w["mean"], "min": -w["max"], "max": -w["min"]} for w in waits),
    ]


def _dominated(point: dict, others: list[dict], per_card: bool) -> bool:
    """Another point is at least as good in all three aims and better beyond the spread
    of the repeats in one."""
    mine = _aims(point, per_card)
    for other in others:
        axes = list(zip(_aims(other, per_card), mine))
        if (
            other is not point
            and all(a["mean"] >= b["mean"] for a, b in axes)
            and any(a["min"] > b["max"] for a, b in axes)
        ):
            return True
    return False


def _meets(point: dict[str, Any], goal: dict[str, float | None]) -> bool:
    """Every repeat keeps the limits, for the wanted share of its requests."""
    cards = goal.get("gpus")
    if cards and point["gpus"] > cards:
        return False
    has_limits = bool(goal.get("ttft_s") or goal.get("tpot_ms"))
    share = goal.get("share")
    if point["goodput"]:
        if share is not None:
            return point["goodput"]["share"]["min"] >= share
        return not has_limits or point["goodput"]["share"]["min"] > 0
    if has_limits and share is not None:
        return False
    limits = (
        (point["ttft_ms_mean"]["max"], 1000 * (goal.get("ttft_s") or 0)),
        (point["tpot_ms_mean"]["max"], goal.get("tpot_ms") or 0),
    )
    return all(not limit or value <= limit for value, limit in limits)


def choose(
    points: list[dict[str, Any]], goal: dict[str, float | None], per_card: bool
) -> dict[str, Any]:
    """Pick among the measured points. `points` get their place on the frontier."""
    for point in points:
        point["meets"] = _meets(point, goal)
    # A configuration that misses the goal can not push one that keeps it aside.
    rivals = [point for point in points if point["meets"]] or points
    for point in points:
        point["frontier"] = point in rivals and not _dominated(point, rivals, per_card)
    for point in points:
        point["versus"] = _versus(point, points)
    able = [point for point in points if point["meets"]]
    if not able:
        return {"status": "none", "best": None, "ties": [], "next": []}
    best = max(able, key=lambda point: _rate(point, per_card)["mean"])
    low = _rate(best, per_card)["min"]
    ties = [p for p in able if p is not best and _rate(p, per_card)["max"] >= low]
    # One run says nothing about its own spread, so it can neither win nor lose.
    single = [p for p in (best, *ties) if len(p["runs"]) < MIN_REPEATS]
    status = "repeat" if single else "tie" if ties else "best"
    index = {id(point): i for i, point in enumerate(points)}
    wanted = single or [
        p for p in points if p["frontier"] and len(p["runs"]) < MIN_REPEATS
    ]
    return {
        "status": status,
        "best": index[id(best)],
        "ties": [index[id(p)] for p in ties],
        "next": [index[id(p)] for p in wanted],
    }


def _map(
    points: list[dict[str, Any]], repeats: list[list], goal: dict, per_card: bool
) -> dict[str, Any] | None:
    """The best configuration for all other latency limits, as far as requests are known."""
    cards = goal.get("gpus")
    known = [
        i
        for i, point in enumerate(points)
        if point["goodput"] and not (cards and point["gpus"] > cards)
    ]
    kept = {
        i: [run["requests"] for run in repeats[i] if run["run"] in points[i]["runs"]]
        for i in known
    }
    # The limits of the goal do not matter here, only what could be reached without them.
    whole = {i: points[i] | {"goodput": None} for i in known}
    best = {
        i for i in known if not _dominated(whole[i], list(whole.values()), per_card)
    }
    share = {i: points[i]["gpus"] if per_card else 1 for i in known}
    layouts = {
        i: (
            points[i]["parallel"],
            json.dumps([points[i]["devices"], _settings(repeats[i][0])]),
        )
        for i in known
    }
    return choice_map.build(kept, share, goal.get("share") or SHARE, best, layouts)


def build(
    runs: list[dict[str, Any]],
    goal: dict[str, float | None] | None = None,
    per_card: bool = False,
    mapped: bool = False,
) -> dict[str, Any]:
    groups: dict[str, dict[tuple, list]] = defaultdict(lambda: defaultdict(list))
    skipped = []
    for run in runs:
        reason = usable(run)
        if reason:
            skipped.append({"run": run["run"], "reason": reason})
            continue
        shape, settings = (
            json.dumps(f(run), sort_keys=True) for f in (_shape, _settings)
        )
        point = (
            run["parallel"],
            tuple(sorted(run["devices"])),
            run["concurrency"],
            settings,
        )
        groups[shape][point].append(run)
    result = []
    for found in groups.values():
        first = next(iter(found.values()))[0]
        measured = [repeats for _, repeats in sorted(found.items())]
        points = [_point(repeats, goal or {}) for repeats in measured]
        for point, differs in zip(
            points, _differs([_settings(r[0]) for r in measured])
        ):
            point["differs"] = differs
        result.append(
            {
                "facts": _shape(first),
                "model": first["model"],
                "host": first["host"],
                "image": first["image"],
                "runner": first["facts"].get("runner"),
                "input": first["workload"].get("--random-input-len"),
                "output": first["workload"].get("--random-output-len"),
                "latest": max(
                    run["run"] for repeats in found.values() for run in repeats
                ),
                "points": points,
                "choice": choose(points, goal or {}, per_card),
                "map": _map(points, measured, goal or {}, per_card) if mapped else None,
            }
        )
    for group, differs in zip(
        result, _differs([group.pop("facts") for group in result])
    ):
        group["differs"] = differs
    result.sort(key=lambda group: (len(group["points"]), group["latest"]), reverse=True)
    return {"groups": result, "skipped": skipped, "per_card": per_card}
