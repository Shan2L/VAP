"""Speed, queue, cards and host while the timed benchmark ran."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean, median
from typing import Any

FILE = "runtime.jsonl"
KV_FULL = 0.95
# Shares of the KV cache or of the time below this are ordinary variation.
TOLERANCE = 0.05
POINTS = 600
COUNTERS = ("prompt_tokens", "generation_tokens", "cache_hits", "cache_queries")
TIMES = ("itl", "ttft", "queue", "prefill", "decode", "e2e")
# These only count up, so the page gets what became of them.
HIDDEN = (
    *COUNTERS,
    "step_tokens",
    "draft",
    "accepted",
    "flops",
    "read_bytes",
    "write_bytes",
)
HIDDEN += (
    "ended",
    "graph",
    *(f"{name}_{part}" for name in TIMES for part in ("sum", "count")),
)
GAUGES = ("busy", "mem_busy", "power_w", "mhz", "mem_mhz")
GAUGES += ("junction_c", "mem_c", "vram_gib", "gtt_gib")
# Less than this is what the driver itself keeps in the memory of the machine.
LENT = 0.5
THROTTLES = ("power", "current", "heat")
# Degrees below its limit from which a card can be slowed down by heat.
NEAR_LIMIT = 5
# A card this far from the median of the others is pointed out.
ODD = {"mhz": 0.95, "junction_c": 12, "busy": 15}
_LOG_LINE = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) .*Running: (\d+) reqs, Waiting: (\d+) reqs.*"
    r"KV cache usage: ([\d.]+)%"
)

Rows = list[dict[str, Any]]


def _from_file(run_dir: Path) -> Rows:
    rows = []
    try:
        text = (run_dir / FILE).read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("load") == "timed":
            rows.append(row)
    return rows


def _from_log(run_dir: Path) -> Rows:
    """vLLM logs its queue every 10 s; the benchmark result says when it was timed."""
    try:
        bench = json.loads((run_dir / "vllm_bench.json").read_text(encoding="utf-8"))
        end = datetime.strptime(bench["date"], "%Y%m%d-%H%M%S")
        start = end - timedelta(seconds=bench["duration"])
        log = (run_dir / "vllm_deploy.log").open(encoding="utf-8", errors="replace")
    except (OSError, ValueError, KeyError, TypeError):
        return []
    rows, year = [], end.year
    with log:
        for line in log:
            match = _LOG_LINE.search(line)
            if not match:
                continue
            time = datetime.strptime(f"{year}-{match[1]}", "%Y-%m-%d %H:%M:%S")
            if start <= time <= end:
                running, waiting = int(match[2]), int(match[3])
                row = {"t": time.timestamp(), "running": running, "waiting": waiting}
                rows.append(row | {"kv": float(match[4]) / 100})
    return rows


def _rates(rows: Rows) -> Rows:
    """vLLM only counts up; what happened between two samples is a speed or a time."""
    found: Rows = []
    before: dict[str, Any] = {}
    for row in rows:
        new = dict(row)
        seconds = row["t"] - before.get("t", row["t"])

        def grown(key, row=row, before=before):
            if key in row and key in before:
                return row[key] - before[key]
            return 0

        if seconds > 0:
            for name, key in (("in", "prompt_tokens"), ("out", "generation_tokens")):
                if key in row and key in before:
                    new[f"{name}_tok_s"] = round(grown(key) / seconds, 1)
            for name, key, unit in (
                ("read_gb_s", "read_bytes", 1e9),
                ("write_gb_s", "write_bytes", 1e9),
                ("used_tops", "flops", 1e12),
            ):
                if grown(key) > 0:
                    new[name] = round(grown(key) / seconds / unit, 1)
            steps = grown("step_tokens_count")
            if steps > 0:
                new["step_ms"] = round(1000 * seconds / steps, 1)
                new["step_tokens"] = round(grown("step_tokens_sum") / steps, 1)
        for name in ("itl", "ttft", "queue"):
            if grown(f"{name}_count") > 0:
                value = 1000 * grown(f"{name}_sum") / grown(f"{name}_count")
                new[f"{name}_ms"] = round(value, 1)
        if "running" in row:
            before = row
        found.append(new)
    return found


def _busy_rows(run_dir: Path) -> tuple[Rows, str, tuple[dict, dict]]:
    """Samples of the timed benchmark while it had requests, and those around them."""
    rows, source = _rates(_from_file(run_dir)), "metrics"
    if not any("running" in row for row in rows):
        rows, source = _from_log(run_dir), "log"
    busy = [i for i, r in enumerate(rows) if r.get("running", 0) + r.get("waiting", 0)]
    if not busy:
        return [], source, ({}, {})
    first, last = busy[0], busy[-1]
    around = rows[max(0, first - 1)], rows[min(len(rows) - 1, last + 1)]
    return rows[first : last + 1], source, around


def _requests(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Where the time of the finished requests went, and how the work was done."""

    def grown(key):
        return after.get(key, 0) - before.get(key, 0)

    found: dict[str, Any] = {}
    count = grown("e2e_count")
    if count > 0:
        found["seconds"] = {
            name: grown(f"{name}_sum") / count
            for name in ("queue", "prefill", "decode", "e2e")
        }
    ended = {key[6:]: grown(key) for key in after if key.startswith("ended_")}
    found["ended"] = {reason: number for reason, number in ended.items() if number > 0}
    if grown("draft_tokens") > 0:
        accepted = grown("accepted_tokens")
        found["draft_accepted"] = accepted / grown("draft_tokens")
        found["tokens_per_draft"] = 1 + accepted / max(1, grown("drafts"))
    prefix = "graph_decode_"
    modes = {key[len(prefix) :]: grown(key) for key in after if key.startswith(prefix)}
    if sum(modes.values()) > 0:
        found["graphs"] = {
            k: v / sum(modes.values()) for k, v in modes.items() if v > 0
        }
        padding = grown("graph_padding_decode")
        found["padding"] = padding / max(1, padding + grown("graph_tokens_decode"))
    return found


def _joules_per_token(rows: Rows, before: dict, after: dict) -> float | None:
    """Energy of all cards of the run for one output token."""
    made = after.get("generation_tokens", 0) - before.get("generation_tokens", 0)
    joules = 0.0
    for row, later in zip(rows, rows[1:]):
        power = [card.get("power_w") for card in (row.get("cards") or {}).values()]
        if not power or None in power:
            return None
        joules += sum(power) * (later["t"] - row["t"])
    return joules / made if made > 0 and joules else None


def cards(rows: Rows, hardware: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every card over the whole time: average, extremes, limits it ran into."""
    known, found = {card["node"]: card for card in hardware}, []
    for node in sorted({node for row in rows for node in row.get("cards") or {}}):
        samples = [row["cards"][node] for row in rows if node in row.get("cards", {})]
        fixed = known.get(node, {})
        card: dict[str, Any] = {
            "node": node,
            "cap_w": fixed.get("power_cap_w"),
            "link": [fixed.get("link_gt_s"), fixed.get("link_width")],
            "limits_c": fixed.get("limits_c") or {},
            "link_errors": fixed.get("link_errors") or 0,
        }
        for key in GAUGES:
            values = [sample[key] for sample in samples if key in sample]
            if values and (key != "gtt_gib" or max(values) >= LENT):
                card[key] = {
                    "avg": fmean(values),
                    "min": min(values),
                    "max": max(values),
                }
        # An idle card reports a power limit as well.
        working = [s for s in samples if s.get("busy", 100) > 50]
        if card["cap_w"] and working:
            near = [s.get("power_w", 0) >= 0.97 * card["cap_w"] for s in working]
            card["at_cap"] = fmean(near)
        told = [s for s in working if "throttle" in s]
        if told:
            share = {
                name: fmean(bool(s["throttle"] >> i & 1) for s in told)
                for i, name in enumerate(THROTTLES)
            }
            # Some drivers report heat on a cold idle card, so it takes a hot one too.
            share["heat"] = fmean(
                bool(s["throttle"] & 4) and _hot(s, card["limits_c"]) for s in told
            )
            card["throttle"] = share
        found.append(card)
    for card in found:
        card["odd"] = _odd(card, found)
    return found


def _hot(sample: dict[str, Any], limits: dict[str, float]) -> bool:
    return any(
        limits.get(part) and sample.get(f"{part}_c", 0) >= limits[part] - NEAR_LIMIT
        for part in ("edge", "junction", "mem")
    )


def _odd(card: dict[str, Any], everyone: list[dict[str, Any]]) -> list[str]:
    if len(everyone) < 3:
        return []

    def usual(key, part):
        return median(other[key][part] for other in everyone if key in other)

    checks = {
        "mhz": lambda x: x["avg"] < ODD["mhz"] * usual("mhz", "avg"),
        "junction_c": lambda x: x["max"]
        > usual("junction_c", "max") + ODD["junction_c"],
        "busy": lambda x: x["avg"] < usual("busy", "avg") - ODD["busy"],
    }
    found = [key for key, check in checks.items() if key in card and check(card[key])]
    speeds = [(c["link"][0] or 0) * (c["link"][1] or 0) for c in everyone]
    own = (card["link"][0] or 0) * (card["link"][1] or 0)
    return found + (["link"] if 0 < own < max(speeds) else [])


def notes(rows: Rows, found: list[dict[str, Any]], load: dict[str, Any]) -> list[str]:
    """What a reader should look at first."""
    text = []
    if load["kv_blocked"] > TOLERANCE:
        text.append(f"{load['kv_blocked']:.0%} 的时间有请求因 KV 缓存已满而排队")
    if load["preemptions"]:
        text.append(f"有 {load['preemptions']:.0f} 次请求被中途抢占，要重新计算")
    hot = [card for card in found if (card.get("throttle") or {}).get("heat", 0) > 0.01]
    for card in hot:
        text.append(
            f"{card['node']} 有 {card['throttle']['heat']:.0%} 的时间因温度降频"
        )
    near = [card["at_cap"] for card in found if "at_cap" in card]
    if near and max(near) > 0.2:
        low, high = min(near), max(near)
        span = (
            f"{low:.0%}"
            if round(low, 2) == round(high, 2)
            else f"{low:.0%} 到 {high:.0%}"
        )
        text.append(f"各卡有 {span} 的时间贴着功耗上限，核心频率受它限制")
    for card in found:
        for key, words in (("mhz", "核心频率低于"), ("busy", "忙碌程度低于")):
            if key in card["odd"]:
                text.append(f"{card['node']} 的{words}其他卡")
        if "link" in card["odd"]:
            speed, width = card["link"]
            text.append(
                f"{card['node']} 的链路只有 {speed:g} GT/s x{width}，比其他卡慢"
            )
        if card["link_errors"]:
            text.append(
                f"{card['node']} 的插槽链路出错 {card['link_errors']} 次，数据要重传"
            )
        if "junction_c" in card["odd"]:
            text.append(f"{card['node']} 明显比其他卡热")
    requests = load.get("requests") or {}
    broken = sum(
        (requests.get("ended") or {}).get(key, 0) for key in ("abort", "error")
    )
    if broken:
        text.append(f"有 {broken:.0f} 个请求没有正常完成，速度不能直接用来对比")
    eager = (requests.get("graphs") or {}).get("none", 0)
    if eager > TOLERANCE:
        text.append(f"{eager:.0%} 的 decode 步没有用上图模式，启动开销更大")
    users = [
        row["host"]["gpu_users"]
        for row in rows
        if "gpu_users" in (row.get("host") or {})
    ]
    if users and max(users) > min(users):
        text.append(
            f"计时期间，这台机器上用显卡的进程数在 {min(users)} 到 {max(users)} 之间变化，"
            "可能有别人的程序在干扰"
        )
    single = [
        row["host"]["cpu_max"] for row in rows if (row.get("host") or {}).get("cpu_max")
    ]
    if single and fmean(single) > 95:
        text.append("有 CPU 线程一直接近满载，调度可能被它拖住")
    return text


def _load(rows: Rows, around: tuple[dict, dict]) -> dict[str, Any]:
    energy = _joules_per_token(rows, *around)
    rows = [row for row in rows if "running" in row]
    known = [row["preemptions"] for row in rows if "preemptions" in row]
    held = [r["waiting"] > 0 and r.get("kv", 0) >= KV_FULL for r in rows]
    asked = [row["cache_queries"] for row in rows if "cache_queries" in row]
    hits = [row["cache_hits"] for row in rows if "cache_hits" in row]
    return {
        "samples": len(rows),
        "running": fmean(row["running"] for row in rows),
        "waiting": fmean(row["waiting"] for row in rows),
        "kv_max": max(row.get("kv", 0) for row in rows),
        # Share of the time in which requests waited because the KV cache was full.
        "kv_blocked": sum(held) / len(held),
        "preemptions": known[-1] - known[0] if known else None,
        "prefix_hit": (
            (hits[-1] - hits[0]) / (asked[-1] - asked[0])
            if hits and asked and asked[-1] > asked[0]
            else None
        ),
        "joules_per_token": energy,
        "requests": _requests(*around),
    }


def series(run_dir: Path) -> dict[str, Any] | None:
    """Samples for the page, in seconds from the first request."""
    rows, source, around = _busy_rows(run_dir)
    if not rows:
        return None
    try:
        text = (run_dir / "hardware.json").read_text(encoding="utf-8")
        hardware = json.loads(text)
    except (OSError, ValueError):
        hardware = []
    start, load = rows[0]["t"], _load(rows, around)
    found = cards(rows, hardware)
    kept = ("step_tokens", "read_gb_s", "write_gb_s")
    return {
        "source": source,
        "load": load,
        "cards": found,
        "notes": notes(rows, found, load),
        "rows": [
            {
                key: value
                for key, value in row.items()
                if key in kept or not key.startswith(("load", *HIDDEN)) and key != "t"
            }
            | {"s": round(row["t"] - start, 1)}
            for row in rows[:: -(-len(rows) // POINTS)]
        ],
    }


def summary(run_dir: Path) -> dict[str, Any] | None:
    rows, source, around = _busy_rows(run_dir)
    return {"source": source, **_load(rows, around)} if rows else None


def differences(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Why the load inside vLLM was not the same in two runs with the same settings."""
    found = []
    sizes = [facts.get("kv_tokens") for facts in (a, b)]
    if all(sizes) and min(sizes) < (1 - TOLERANCE) * max(sizes):
        found.append("kv_tokens")
    loads = [facts.get("runtime") or {} for facts in (a, b)]
    if any(load.get("kv_blocked", 0) > TOLERANCE for load in loads):
        found.append("kv_blocked")
    if any(load.get("preemptions") for load in loads):
        found.append("preemptions")
    return found
