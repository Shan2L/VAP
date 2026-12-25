"""Whether a run is fit to be the baseline, and how much memory it leaves elsewhere."""

from __future__ import annotations

from typing import Any

from vap.analysis import runtime
from vap.analysis.parallel.layout import Plan

GIB = 1024**3
# Above these shares of the time per token the baseline explains too little itself.
MAX_UNTRACED = 0.2
MAX_EXCESS = 0.05
MIN_COVERED = 0.4


def kv_heads(shape: dict[str, Any], tp: int) -> float:
    """KV heads on one card; with more cards than heads they are copied."""
    return max(1.0, shape["kv_heads"] / tp)


def _expert_gib(shape: dict[str, Any], layers: int) -> float:
    keys = ("experts", "hidden_size", "expert_width", "dtype_bytes")
    if not all(shape.get(key) for key in keys):
        return 0.0
    count, hidden, width, size = (shape[key] for key in keys)
    return 3 * count * hidden * width * layers * size / GIB


# Every other replica takes this much of a card, measured with 2 to 8 replicas.
REPLICA_GIB = 2.1


def memory(
    facts: dict[str, Any], shape: dict[str, Any], layers: int, base: Plan, target: Plan
) -> dict[str, float] | None:
    """Weights and KV cache of one card of the target, from the baseline's log.

    What the weights give up becomes KV cache; everything else on the card is taken
    as unchanged. `kv_tokens` is what one replica can hold."""
    weights, free, tokens = (
        facts.get(k) for k in ("weights_gib", "kv_gib", "kv_tokens")
    )
    if not weights or not free or not tokens or not shape.get("kv_heads"):
        return None

    def share(plan: Plan) -> float:
        return 1 / (plan.tp * plan.pp)

    total = weights / share(base)
    experts = min(_expert_gib(shape, layers), 0.98 * total) / base.dp
    # Experts are shared by all replicas, everything else exists in each of them.
    own = (total - experts) * share(target)
    after = own + experts * base.dp * share(target) / target.dp
    left = free + weights - after - REPLICA_GIB * (target.dp - base.dp)
    per_token = (kv_heads(shape, base.tp) / base.pp) / (
        kv_heads(shape, target.tp) / target.pp
    )
    return {
        "weights_gib": after,
        "kv_gib": left,
        "kv_tokens": max(0.0, tokens * left / free * per_token),
    }


def problems(
    result: dict[str, Any],
    prediction: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """What makes the baseline slower or less certain than it has to be. Anything
    listed here would otherwise pass as a cost of the parallel layout."""
    meta = result["meta"]
    facts, bench = meta.get("facts") or {}, meta.get("bench") or {}
    found = []

    def add(key: str, text: str) -> None:
        found.append({"key": key, "text": text})

    if meta.get("timing_source") != "profiler_off":
        add("timing", "计时时开着 Profiler，速度偏慢")
    if not (meta.get("workload") or {}).get("warm-up"):
        add("warm-up", "压测前没有预热，速度可能偏低")
    if {"kv_blocked", "preemptions"} & set(runtime.differences(facts, {})):
        add("kv", "KV 缓存占满过，请求在排队")
    faults = (state or {}).get("faults") or []
    for node in sorted({node for fault in faults for node in fault["nodes"]}):
        add("hardware", f"{node} 硬件测试有异常，详见连接机器页")
    work = (result["phases"].get("decode") or {}).get("work") or {}
    if work and work.get("covered", 1) < MIN_COVERED:
        add("steps", f"只有 {work['covered']:.0%} 的步能对上同一组 kernel")
    if prediction:
        total = bench["tpot_ms_mean"]
        parts = prediction["parts_ms"]
        if parts["rest"]["baseline"] > MAX_UNTRACED * total:
            add(
                "untraced",
                f"每 Token 有 {parts['rest']['baseline']:.1f} ms 不在 Trace 里",
            )
        if prediction["inherited_ms"] > MAX_EXCESS * total:
            add(
                "transfer",
                f"通信比机器实测每 Token 多 {prediction['inherited_ms']:.1f} ms",
            )
    return found
