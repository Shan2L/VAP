"""Where the time of one output token should go with another layout.

    ideal      the useful work of the baseline, spread evenly over all cards
    expected   what the layout costs on top: copied work, small batches, transfers,
               waiting for the pipeline or other replicas, uneven experts, idle time
    inherited  transfers of the baseline that were slower than the machine test
    measured   comes from the target run; what is left over is unexplained

Compute follows the shapes seen in the baseline, communication the machine test.
Nothing of the target run is used. A few shares were measured once and hold for both
card types tested; waiting is copied from the baseline. Only TP was confirmed by runs
that took no part in this, so other layouts are returned with `checked` false.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vap.analysis import comm_model, hardware, runtime
from vap.analysis.attribution import steps_per_round
from vap.analysis.parallel import baseline, layout
from vap.analysis.parallel.layout import Plan
from vap.remote import rules

SCHEMA = 3
# The machine test times products of a 64 x 2048 matrix with a 2048 x N one.
PROBE_ROWS, PROBE_WIDTH = 64, 2048
# Below this share of compute time with a known rule the prediction is refused.
MIN_KNOWN = 0.9
# Build of vLLM, model runner and card whose TP forecasts held against real runs; more are
# added on their own (vap/server/verified.py). The full version from the log counts: image
# tags name another one, and every build may split, batch or exchange differently.
VERIFIED = {("0.32.1.dev0+g5df63a720.d20261119", "V1", "AMD Radeon AI PRO R9700")}
# Fitted to 18 traced runs of one model on R9700 and W7900, 8 to 64 requests per card.
# Share of a kernel's time that stays however few requests there are. Attention and
# experts carry over from one card type to the other within about 15% for most layouts;
# "gemm" and "small" scatter far more, single layouts are off by up to twice.
FIXED = {"attention": 0.58, "experts": 0.60, "gemm": 0.18, "small": 0.46}
# Share of the experts' time that stays when every card holds fewer of them.
FIXED_SPLIT = 0.26
# Growth for every halving of the TP cards: the matrices on a card get wider.
WIDER = {"gemm": 0.46, "small": 0.08}
# First tokens of other requests interrupt decoding; their compute is shared by all cards.
SHARED_REST = 0.74
# Handing a batch to the next pipeline stage, and keeping replicas in step.
HANDOVER_US, REPLICA_IDLE = 5300.0, 1.25
# Requests in the largest batch of a pipeline. vLLM fills batches as requests come and
# never evens them out: 43 + 21 with two stages, 31 + 31 + 2 with four.
LARGEST = {1: 1.0, 2: 2 / 3}
# What the forecast assumes about vLLM, see `vap.remote.rules`.
RULES = {
    "tp": "TP 切分和通信",
    "pp": "PP 分批",
    "dp": "DP 副本同步",
    "experts": "专家层的数据交换",
}
# A forecast holds when it is this close; waiting and idle time as a share of the token.
MAX_TOTAL, MAX_PART, MAX_WAIT = 0.10, 0.20, 0.05
# Least range for PP and DP. The fitted runs were up to 31% slower than the forecast
# and at most 6% faster.
FASTER, SLOWER = 0.10, 0.30
# Range after a measured run of a similar layout corrected the forecast. With TP8, one PP2
# and one DP2 run per machine 14 other layouts were off by 8% at most, and by 23% when
# everything known about PP and DP was taken out, as if a new version had changed it.
SAMPLED, SAMPLED_CHANGED = 0.12, 0.25
_EXPERTS = re.compile(r"fused_moe|act_and_mul", re.IGNORECASE)
# These see the tokens of all replicas, after the exchange between them.
_GATHERED = re.compile(r"moe_align|moe_sum|expert_tokens", re.IGNORECASE)
REASONS = {
    "split": "split over the cards",
    "same": "same work on every card",
    "kv_heads": "follows the KV heads per card",
    "qkv": "queries split, keys and values follow the KV heads",
    "load": "only the number of requests changes",
    "unknown": "no rule, kept as in the baseline",
}
COMPUTE = ("gemm", "attention", "moe", "linear", "other", "memcpy")


class NotPredictable(ValueError):
    pass


def _sizes(row: dict[str, Any], shape: dict[str, Any], a: int, b: int) -> tuple:
    """[input, output] of a weight matrix on the target, and the rule used."""
    width, out = row["dims"]
    whole = {shape["hidden_size"], shape.get("experts"), 1}
    ratio = a / b
    if row["place"] == "qkv" and shape.get("head_dim"):
        kv = 2 * baseline.kv_heads(shape, a) * shape["head_dim"]
        if out > kv:
            after = (out - kv) * ratio + 2 * baseline.kv_heads(shape, b) * shape[
                "head_dim"
            ]
            return width, after, "qkv"
    if width in whole and out in whole:
        # A split size can equal the hidden size; two whole sides that both are the
        # hidden size do not occur in a tensor-parallel layer.
        if width == out:
            return width, out * ratio, "split"
        return width, out, "same"
    if width in whole:
        return width, out * ratio, "split"
    if out in whole:
        return width * ratio, out, "split"
    return width, out, "unknown"


def _curve(points: list[list[float]], area: float) -> float:
    """Time of a product with that many weights, from the measured widths."""
    width = area / PROBE_WIDTH
    if width <= points[0][0]:
        return points[0][1]
    if width >= points[-1][0]:
        return points[-1][1] * width / points[-1][0]
    for (low, first), (high, second) in zip(points, points[1:]):
        if width <= high:
            return first + (second - first) * (width - low) / (high - low)
    raise AssertionError


def _small_gemm(profile: dict[str, Any]) -> list[list[float]]:
    """Median card at every width; time never falls when the work grows."""
    cards = [card.get("small_gemm_us") or [] for card in profile.get("compute") or []]
    if not cards or not all(cards):
        return []
    points: list[list[float]] = []
    for rows in zip(*cards, strict=True):
        values = sorted(us for _, us in rows)
        points.append([rows[0][0], values[len(values) // 2]])
    for i in range(len(points) - 2, -1, -1):
        points[i][1] = min(points[i][1], points[i + 1][1])
    return points


def _other_ratio(row: dict[str, Any], shape: dict[str, Any], ratio: float) -> tuple:
    if row["place"] == "last":
        return 1.0, "same"
    if row["dims"] is None:
        return 1.0, "unknown"
    before = after = 0.0
    for dims in row["dims"]:
        size = math.prod(dims)
        whole = {shape["hidden_size"], shape.get("experts")} & set(dims) or size == 1
        before += size
        after += size * (1.0 if whole else ratio)
    scale = after / before
    return scale, "same" if scale > 0.99 else "split"


def _scale(row: dict, shape: dict, a: int, b: int) -> tuple[float, str]:
    """Work of a kernel on one card with `b` TP cards instead of `a`."""
    kind = row["kind"]
    if a == b:
        return 1.0, "load"
    if kind == "gemm":
        if not row["dims"]:
            return 1.0, "unknown"
        width, out, rule = _sizes(row, shape, a, b)
        return width * out / math.prod(row["dims"]), rule
    if kind == "linear" or _EXPERTS.search(row["name"]):
        return a / b, "split"
    if kind == "attention":
        return baseline.kv_heads(shape, b) / baseline.kv_heads(shape, a), "kv_heads"
    if kind == "moe":
        return 1.0, "same"
    return _other_ratio(row, shape, a / b)


def largest(target: Plan, requests: float, evenness: float | None = None) -> float:
    """Requests in the largest batch. It sets the speed: no batch gets its next token
    before it went through all stages. `evenness` of a measured pipeline replaces the
    usual sizes: 1 when all batches are equal, 0 when one holds everything."""
    if evenness is not None:
        return requests / target.dp * target.pp**-evenness
    return requests / target.dp * LARGEST.get(target.pp, 1 / 2)


def evenness(result: dict[str, Any]) -> float | None:
    """How evenly this traced pipeline spread its requests, for `largest`."""
    topology, concurrency = result["meta"]["topology"], result["meta"].get(
        "concurrency"
    )
    batch = (result["phases"].get("decode") or {}).get("largest_batch")
    pp = topology.get("pp", 1)
    if pp < 2 or not batch or not concurrency:
        return None
    share = min(1.0, batch * topology.get("dp", 1) / concurrency)
    return min(1.0, -math.log(share) / math.log(pp))


def compute_rows(
    work: dict[str, Any],
    shape: dict[str, Any],
    a: int,
    target: Plan,
    base_requests: float,
    requests: float,
    profile: dict[str, Any],
    batch: float | None = None,
) -> list[dict[str, Any]]:
    """Every kernel group with its time for one pass of a batch through the model.

    `useful_us` is the part of the whole machine's work this kernel stands for, as
    card time: without starting costs and counting copies only once. `linear_us` is
    the time of the pass if it followed the size of the batch, copies included, and
    `expected_us` adds what does not."""
    points = _small_gemm(profile)
    launch = min(row["us"] / row["calls"] for row in work["rows"])
    load = (batch or largest(target, requests)) / base_requests
    done = []
    for row in work["rows"]:
        us, calls = row["us"], row["calls"]
        scale, rule = _scale(row, shape, a, target.tp)
        single, _ = _scale(row, shape, a, 1)
        gathered = target.dp if _GATHERED.search(row["name"]) else 1
        per_batch = scale * load * gathered
        if row["kind"] == "gemm" and points:
            # Without shapes the middle of the measured widths stands in.
            size = math.prod(row["dims"] or (PROBE_WIDTH, PROBE_WIDTH))
            size *= base_requests / PROBE_ROWS
            top = points[-1][1] / (points[-1][0] * PROBE_WIDTH)
            now = _curve(points, size)
            variable = us * min(1.0, top * size / now)
            expected = us * _curve(points, size * per_batch) / now
        else:
            variable = us if row["kind"] == "gemm" else us - launch * calls
            expected = us - variable + variable * per_batch
        kind = {"output": "gemm"}.get(family(row), family(row))
        if load == 1 and target.dp == 1 and target.tp >= a:
            pass  # Only the split changes; that rule was confirmed by blind runs.
        elif kind == "attention":
            expected = us * (FIXED[kind] + (1 - FIXED[kind]) * load * scale)
        elif kind == "experts":
            share = a / (target.tp * target.dp)
            tokens = load * target.dp
            expected = us * (FIXED_SPLIT + (1 - FIXED_SPLIT) * share)
            expected *= FIXED[kind] + (1 - FIXED[kind]) * tokens
        elif kind in WIDER:
            wider = 1 + WIDER[kind] * max(0.0, math.log2(a / target.tp))
            expected = us * wider * (FIXED[kind] + (1 - FIXED[kind]) * load)
        # A kernel beside a longer one is stretched by it, so both shrink together.
        seen = 1 - row["hidden_us"] / us if us else 0.0
        # With replicas the experts wait for tokens and nothing runs beside them.
        shown = 1.0 if target.dp > 1 and shape.get("experts") else seen
        done.append(
            {
                **row,
                "rule": rule,
                "expected_us": expected,
                "linear_us": variable * per_batch,
                "useful_us": variable * single * requests / base_requests,
                # What the kernel adds to the step, beside other streams.
                "seen": seen,
                "shown": shown,
                "seen_us": us * seen,
                "expected_seen_us": expected * shown,
            }
        )
    return done


def _curve_of(profile: dict | None, op: str, devices: list[str]) -> list | None:
    """Measured (bytes, us) of the operation over exactly these cards."""
    if not profile:
        return None
    nodes = hardware.nodes(profile)[: len(devices)]
    if set(nodes) != {device.rsplit("/", 1)[-1] for device in devices}:
        return None
    return comm_model.curves(profile, op).get(len(devices))


def transfers(
    data: dict[str, Any],
    shape: dict[str, Any],
    layers: int,
    target: Plan,
    batch: float,
    base: tuple[dict | None, list[str]],
    machine: tuple[dict, list[str]],
) -> list[dict[str, Any]]:
    """Collectives of one round: baseline time, what the machine test says about it,
    and the time on the target's cards. `excess_us` is what the baseline needed
    beyond the machine test; it may also grow with the test (`high`)."""
    a, b, before = len(base[1]), target.tp, data["sequences_per_step"]
    token = shape["hidden_size"] * shape["dtype_bytes"]
    old, new = before * token, batch * token
    chosen = {device.rsplit("/", 1)[-1] for device in machine[1]}
    names = [node for node in hardware.nodes(machine[0]) if node in chosen]

    def delay(dim: str, op: str, size: float) -> float:
        """The probe timed smaller groups only on the first cards; others may have a
        slower link, and everybody waits for the slowest group."""
        if len(names) != target.cards:
            return 0.0
        cards = [[names[i] for i in group] for group in layout.groups(target, dim)]
        return hardware.group_delay_us(machine[0], op, size, cards)

    rows = []
    for row in data.get("collectives") or []:
        if row["dim"] != "tp":
            continue
        op, us, role = row["op"], row["xfer_us_mean"], row["role"]
        count = row["count_per_step"]
        shared = {"dim": "tp", "op": op, "role": role, "baseline_count": count}
        gone = b == 1 or (
            role == "mlp" and target.splits_tokens and shape.get("experts")
        )
        if gone:
            nothing = dict.fromkeys(
                ("tested_us", "excess_us", "expected_us", "high_us"), 0.0
            )
            rows.append(
                {**shared, "count": 0, "baseline_us": us, **nothing, "basis": "gone"}
            )
            continue
        # Only all-reduces carry one hidden state per token.
        known = op == "all_reduce"
        first = _curve_of(base[0], op, base[1]) if known else None
        second = None
        if known:
            second = (
                _curve_of(machine[0], op, machine[1])
                if b == len(machine[1])
                else comm_model.curves(machine[0], op).get(b)
            )
        tested = comm_model.interpolate(first, old) if first else None
        excess = 0.0
        if second:
            alone, basis = comm_model.interpolate(second, new), "measured"
            alone = max(alone + delay("tp", op, new), 0.0)
            excess = us - tested if tested else 0.0
            # Faster than the test is no fault of the baseline, so it is kept.
            expected = alone + min(excess, 0.0)
            high = max(alone * us / tested, alone) if tested else alone
        else:
            scale, basis = (
                (1.0, "load")
                if a == b
                else comm_model.ratio(op, a, b, old if known else None, machine[0])
            )
            if scale is None:
                raise NotPredictable(f"没有 {op} 的通信模型")
            expected = high = us * scale * new / old
        excess = max(excess, 0.0)
        rows.append(
            {
                **shared,
                "count": count,
                "baseline_us": us,
                "tested_us": tested,
                "excess_us": excess,
                "expected_us": expected,
                "high_us": max(high, expected + excess),
                "basis": basis,
            }
        )
    for row in layout.exchanges(target, batch, layers, shape):
        us = comm_model.time_us(machine[0], row["op"], row["cards"], row["bytes"])
        if us is None:
            raise NotPredictable(f"机器测试里没有 {row['op']}")
        us = max(us + delay(row["dim"], row["op"], row["bytes"]), 0.0)
        nothing = {"baseline_count": 0, "baseline_us": 0.0, "tested_us": None}
        rows.append(
            {
                **row,
                **nothing,
                "excess_us": 0.0,
                "expected_us": us,
                "high_us": us,
                "basis": "rule",
            }
        )
    return rows


def family(row: dict[str, Any]) -> str:
    """What a kernel does for the model, for telling shared work from copied work."""
    if row["kind"] in ("attention", "linear", "gemm"):
        return row["kind"]
    if _EXPERTS.search(row["name"]):
        return "experts"
    if row["place"] == "last":
        return "output"
    return "router" if row["kind"] == "moe" else "small"


def software(facts: dict[str, Any], profile: dict[str, Any]) -> tuple[str | None, ...]:
    """What a verification holds for: build of vLLM, model runner and card."""
    # Some drivers name single cards differently, so the most common name counts.
    names = Counter(name for name in profile.get("names") or [] if name)
    card = names.most_common(1)[0][0] if names else None
    return facts.get("vllm"), facts.get("runner"), card


def misses(
    found: dict[str, Any], tpot: float, parts: dict[str, float]
) -> list[tuple[str, float]]:
    """Parts of a forecast too far from the run, with the relative error."""
    expected = {key: row["expected"] for key, row in found["parts_ms"].items()}
    expected["transfer"] += found["inherited_ms"]

    def error(value: float, real: float) -> float:
        return value / real - 1 if real > 0 else 0.0

    total = error(found["forecast_ms"], tpot)
    rows = [("total", total)] if abs(total) > MAX_TOTAL else []
    for key in ("compute", "transfer"):
        if abs(off := error(expected[key], parts[key])) > MAX_PART:
            rows.append((key, off))
    off = sum(expected[key] - parts[key] for key in ("wait", "idle")) / tpot
    return rows + ([("wait", off)] if abs(off) > MAX_WAIT else [])


def _unproven(
    target: Plan,
    a: int,
    shape: dict[str, Any],
    build: tuple,
    verified: set[tuple],
    code: dict[str, str | None] | None,
    sample: str | None,
) -> tuple[list[str], bool]:
    """What no measured run has confirmed yet, of the software and of the layout, and
    whether vLLM works differently where it matters."""
    found = []
    proven = build in verified and None not in build
    meet = target.dp > 1 and bool(shape.get("experts"))
    # A checked TP run already says that its rule holds.
    needed = {"tp": target.tp > 1 and not proven, "pp": target.pp > 1}
    needed |= {"dp": meet, "experts": meet}
    differs = rules.changed(code, [rule for rule, used in needed.items() if used])
    if differs:
        names = "、".join(RULES[rule] for rule in differs)
        found.append(
            f"这个 vLLM 改过{names}，已按 {sample} 的实测修正，误差可能到 25%"
            if sample
            else f"这个 vLLM 改过{names}，要实测一个相近的组合才能修正"
        )
    elif differs is None and not proven:
        found.append("还没检查这个镜像的 vLLM 代码，重新做一次镜像测试就会检查")
    if not proven:
        version, runner, card = build
        found.append(
            f"vLLM {version or '版本未知'}（{runner or '执行器未知'}，"
            f"{card or '显卡未知'}）还没有通过对账"
        )
    if sample:
        found.append(f"只按 {sample} 的实测修正过，自己还没被别的实验验证")
    if target.pp > 1 and not sample:
        found.append("PP：每批有多少请求按几次实测归纳，换了负载可能不同")
    if target.dp > 1 and not sample:
        found.append(
            "DP：副本互相等待的时间在不同机器上差别很大"
            if shape.get("experts")
            else "DP：请求在副本间分得不均的影响没有实测过"
        )
    if target.ep:
        found.append("EP：专家冷热不均只按随机分布估计，实际只会更不均")
    if target.tp < a:
        found.append("TP 比基线小，反向推算没有实测过")
    return found, bool(differs)


def predict(
    result: dict[str, Any],
    target: Plan | int,
    devices: list[str],
    target_profile: dict[str, Any] | None,
    base_profile: dict[str, Any] | None = None,
    requests: float | None = None,
    verified: set[tuple] | None = None,
    sample: str | None = None,
    even: float | None = None,
) -> dict[str, Any]:
    """Time per output token with the target layout, for the same total number of
    running requests unless `requests` says otherwise.

    `sample` names a measured run of a similar layout that will correct the result with
    `adjusted`, `even` is the `evenness` of its batches."""
    target = Plan(tp=target) if isinstance(target, int) else target
    meta = result["meta"]
    topology, bench = meta["topology"], meta.get("bench") or {}
    data, shape = result["phases"].get("decode"), meta.get("model_shape") or {}
    a, b = topology["tp"], target.tp
    if meta["gpus"] != a:
        raise NotPredictable("基线必须是只用 TP 的实验")
    if a < 2 and b > 1:
        raise NotPredictable("单卡基线看不到 TP 通信，请用 TP2 或以上的实验作基线")
    if max(a, b) % min(a, b):
        raise NotPredictable("TP 要是基线的整数倍或整数分之一")
    if len(devices) != target.cards:
        raise NotPredictable("选的卡数和并行方式不一致")
    if not data or not data.get("work"):
        raise NotPredictable("基线的 Trace 里没有可用的 Decode 步")
    if not data["work"]["shapes_from"] and a != b:
        raise NotPredictable("基线的 Trace 没有记录矩阵尺寸")
    if not all(shape.get(k) for k in ("hidden_size", "kv_heads", "dtype_bytes")):
        raise NotPredictable("缺少模型的 config.json")
    if not target_profile:
        raise NotPredictable("目标卡还没做过这个镜像的通信测试，请先到连接机器页测试")
    tpot, median = bench.get("tpot_ms_mean"), bench.get("itl_ms_median")
    if not tpot or not median:
        raise NotPredictable("基线没有压测计时")
    base_devices = (meta.get("deployment") or {}).get("devices") or []
    if len(base_devices) != a:
        raise NotPredictable("基线没有记录用了哪些卡")
    layers = (meta.get("layout") or {}).get("num_layers") or 1
    if target.pp > layers:
        raise NotPredictable("PP 段数比模型层数还多")

    sequences = data["sequences_per_step"]
    requests = requests or sequences
    batch = largest(target, requests, even)
    if batch < 1:
        raise NotPredictable("并发太低，分不满每个批次")
    if target.pp > 1 and target.dp > 1 and shape.get("experts") and not sample:
        # Every step of one replica makes all others run an empty one.
        raise NotPredictable(
            "PP 和 DP 一起用时，副本会反复互相空等，规则推算不准。"
            "先实测一个段数和副本数都相同的组合，就能推算其他的"
        )
    rows = compute_rows(
        data["work"], shape, a, target, sequences, requests, target_profile, batch
    )
    # Work beside a longer kernel adds nothing to the step, so it needs no rule.
    total = sum(row["seen_us"] for row in rows)
    known = 1 - sum(row["seen_us"] for row in rows if row["rule"] == "unknown") / total
    if known < MIN_KNOWN:
        raise NotPredictable(f"只有 {known:.0%} 的计算时间知道怎么随并行变化")

    step = data["mean"]["__step__"]
    seen = sum(row["seen_us"] for row in rows)
    base_compute = sum(step[kind] for kind in COMPUTE)
    # The table covers the usual steps, the mean covers all of them.
    cover = base_compute / seen
    kinds: dict[str, dict[str, float]] = {}
    for row in rows:
        kind = kinds.setdefault(row["kind"], {"baseline": 0.0, "expected": 0.0})
        kind["baseline"] += row["seen_us"] / 1000
        kind["expected"] += row["expected_seen_us"] / 1000

    def total_of(key: str) -> float:
        return cover * sum(
            row[key] * row["seen" if key == "useful_us" else "shown"] for row in rows
        )

    # One pass handles the largest batch; a card does its stage of all batches.
    own = requests / target.dp / batch / target.pp
    useful, linear, whole = map(total_of, ("useful_us", "linear_us", "expected_us"))
    ideal = useful / target.cards
    small = (whole - linear) / target.pp
    pipeline = whole - small - own * linear
    copies: dict[str, float] = {}
    for row in rows:
        extra = own * row["linear_us"] * row["shown"]
        extra -= row["useful_us"] * row["seen"] / target.cards
        name = family(row)
        copies[name] = copies.get(name, 0.0) + cover * extra / 1000
    excess = layout.expert_excess(
        target, batch * target.dp, shape.get("experts_per_token") or 1
    )
    experts = (
        excess
        * cover
        * sum(row["expected_seen_us"] for row in rows if family(row) == "experts")
    )
    compute = whole + experts

    comms = transfers(
        data,
        shape,
        layers,
        target,
        batch,
        (base_profile, base_devices),
        (target_profile, devices),
    )
    before = sum(row["baseline_count"] * row["baseline_us"] for row in comms)
    base_transfer = step["comm_xfer"] + step["comm_unmatched"]
    traced = base_transfer / before if before else 1.0

    def moved(key: str) -> float:
        return traced * sum(row["count"] * row[key] for row in comms)

    transfer, inherited = moved("expected_us"), moved("excess_us")
    overlap, idle = step["overlap"], step["idle"] + step["bubble"]
    # Cards wait for each other only where they exchange something every layer.
    meets = b > 1 or (target.dp > 1 and bool(shape.get("experts")))
    waiting = step["comm_wait"] if meets else 0.0
    base_rest = 1000 * tpot - sum(step.values())
    rest = base_rest * (1 - SHARED_REST + SHARED_REST * a / target.cards)
    base_idle = idle
    # Every stage is a step of its own.
    idle *= target.pp * (REPLICA_IDLE if target.dp > 1 else 1)
    handover = HANDOVER_US * target.pp if target.pp > 1 else 0.0
    expected = compute + overlap + transfer + waiting + idle + handover + rest
    # What is only copied may also shrink with the compute.
    copied = waiting + base_idle + overlap + rest
    margin = abs(copied * (1 - compute / base_compute))
    slower = margin + moved("high_us") - transfer - inherited
    if target.pp > 1 or target.dp > 1:
        margin, slower = max(margin, FASTER * expected), max(slower, SLOWER * expected)
    line = {
        "compute": (base_compute, compute),
        "transfer": (base_transfer, transfer),
        "wait": (step["comm_wait"], waiting),
        "idle": (base_idle, idle + handover),
        "overlap": (overlap, overlap),
        "rest": (base_rest, rest),
    }
    losses = {
        "copies": own * linear - ideal,
        "small": small,
        "pipeline": pipeline,
        "experts": experts,
        "transfer": transfer,
        "wait": waiting,
        "idle": idle + overlap,
        "handover": handover,
        "rest": rest,
    }
    facts = meta.get("facts") or {}
    build = software(facts, target_profile)
    code = target_profile.get("rules")
    unproven, changed = _unproven(
        target, a, shape, build, verified or VERIFIED, code, sample
    )
    forecast = expected + inherited
    return {
        "schema": SCHEMA,
        "baseline": {
            "run": meta.get("run_dir") or meta.get("trace_dir"),
            "analysis_schema": result["schema_version"],
            "parallel": meta["parallel"],
            "devices": base_devices,
            "tpot_ms": tpot,
            "concurrency": meta.get("concurrency"),
            "sequences": sequences,
        },
        "target": {**asdict(target), "devices": sorted(devices), "requests": requests},
        "machine_test": {
            "measured": target_profile["measured"],
            "image": target_profile["image"],
            "baseline_measured": (base_profile or {}).get("measured"),
        },
        "useful_card_ms": useful / 1000,
        "ideal_ms": ideal / 1000,
        "losses_ms": {key: us / 1000 for key, us in losses.items()},
        "copies_ms": copies,
        "expected_ms": expected / 1000,
        "inherited_ms": inherited / 1000,
        "forecast_ms": forecast / 1000,
        "range_ms": [(forecast - margin) / 1000, (forecast + slower) / 1000],
        "parts_ms": {
            key: {"baseline": x / 1000, "expected": y / 1000}
            for key, (x, y) in line.items()
        },
        "memory": baseline.memory(facts, shape, layers, Plan(tp=a), target),
        "checked": not unproven,
        "unproven": unproven,
        "changed": changed,
        "software": build,
        "kinds_ms": kinds,
        "known": known,
        "kernels": rows,
        "transfers": comms,
    }


def _ledger(result: dict[str, Any]) -> dict[str, float] | None:
    """Measured time per output token of one request by kind, ms, from every decode step
    of the trace. Holds for any version of vLLM: no rule is used."""
    data, meta = result["phases"].get("decode"), result["meta"]
    found = (data or {}).get("per_token")
    if not found:
        return None
    running = _running(result)
    return {kind: us * running / 1000 for kind, us in found["parts_us"].items()}


def _running(result: dict[str, Any]) -> float:
    """Requests one replica really works on; a full KV cache keeps others waiting."""
    meta = result["meta"]
    topology, load = meta.get("topology") or {}, kv_limit(meta)
    shown = result["phases"]["decode"]["per_token"]["sequences"]
    if topology.get("pp", 1) < 2 or not meta.get("concurrency"):
        return shown
    # The batches of a pipeline take turns, so more requests run than one step shows.
    total = load["running"] if load else meta["concurrency"]
    return max(shown, total / topology.get("dp", 1))


def kv_limit(meta: dict[str, Any]) -> dict[str, float] | None:
    """What a full KV cache did to the run, from the metrics of vLLM. None if nothing."""
    load = (meta.get("facts") or {}).get("runtime") or {}
    if not load.get("preemptions") and load.get("kv_blocked", 0) <= runtime.TOLERANCE:
        return None
    return {
        key: load.get(key) or 0.0 for key in ("kv_blocked", "preemptions", "running")
    }


def _kernel_family(kind: str, name: str) -> str:
    return family({"kind": kind, "name": name, "place": ""})


def measured(result: dict[str, Any]) -> dict[str, float] | None:
    """The same parts as `parts_ms` for a run that has a trace, per output token."""
    data = result["phases"].get("decode")
    tpot = (result["meta"].get("bench") or {}).get("tpot_ms_mean")
    if not data or not tpot:
        return None
    ledger = _ledger(result)
    if ledger:
        parts = {
            "compute": sum(ledger[kind] for kind in COMPUTE),
            "transfer": sum(
                ledger[k] for k in ("comm_xfer", "comm_unmatched", "pp_xfer")
            ),
            "wait": ledger["comm_wait"],
            "idle": sum(ledger[k] for k in ("idle", "bubble", "between")),
            "overlap": ledger["overlap"],
        }
        return {**parts, "rest": tpot - sum(parts.values())}
    rounds = steps_per_round(result, "decode") / 1000
    step = data["mean"]["__step__"]
    parts = {
        "compute": sum(step[kind] for kind in COMPUTE) * rounds,
        "transfer": (step["comm_xfer"] + step["comm_unmatched"] + step["pp_xfer"])
        * rounds,
        "wait": step["comm_wait"] * rounds,
        "idle": (step["idle"] + step["bubble"]) * rounds,
        "overlap": step["overlap"] * rounds,
    }
    return {**parts, "rest": tpot - sum(parts.values())}


def nearest(target: Plan, plans: list[Plan]) -> int | None:
    """Which measured layout says most about what the target costs beyond the rules."""

    def gap(x: int, y: int) -> float:
        return abs(math.log2(x / y))

    fitting = []
    for i, plan in enumerate(plans):
        apart = gap(plan.pp, target.pp) + gap(plan.dp, target.dp)
        mixed = target.pp > 1 and target.dp > 1
        same = (plan.pp > 1, plan.dp > 1) == (target.pp > 1, target.dp > 1)
        # Replicas of a pipeline wait for each other in a way that depends on both.
        if same and not (mixed and apart):
            fitting.append((apart, plan.ep != target.ep, gap(plan.tp, target.tp), i))
    return min(fitting)[-1] if fitting else None


def adjusted(
    found: dict[str, Any],
    sample: dict[str, Any],
    tpot: float,
    parts: dict[str, float] | None,
) -> dict[str, Any]:
    """The forecast plus what a similar layout needed beyond its own forecast.

    New versions of vLLM and slow machines shift similar layouts alike, so one measured
    run corrects the others even when a rule no longer holds."""
    shift = tpot - sample["forecast_ms"]
    moved = {"rest": shift}
    if parts:
        moved = {
            key: ms - sample["parts_ms"][key]["expected"] for key, ms in parts.items()
        }
        moved["transfer"] -= sample["inherited_ms"]
    forecast = found["forecast_ms"] + shift
    width = SAMPLED_CHANGED if found["changed"] else SAMPLED
    return {
        **found,
        "losses_ms": {**found["losses_ms"], "sample": shift},
        "parts_ms": {
            key: {**row, "expected": row["expected"] + moved.get(key, 0.0)}
            for key, row in found["parts_ms"].items()
        },
        "expected_ms": found["expected_ms"] + shift,
        "forecast_ms": forecast,
        "range_ms": [forecast * (1 - width), forecast * (1 + width)],
    }


def lock(prediction: dict[str, Any], folder: Path) -> Path:
    """Write the prediction once; the file name carries its content."""
    record = {**prediction, "locked": time.strftime("%Y-%m-%d %H:%M:%S")}
    text = json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{digest[:12]}.json"
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return path


def intact(path: Path) -> bool:
    digest = hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
    return path.stem.endswith(digest[:12])
