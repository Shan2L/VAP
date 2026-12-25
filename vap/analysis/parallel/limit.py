"""How far a traced run is from what the hardware allows.

The limit takes no kernel time from any run. The work comes from the model and the
requests, the speed from healthy cards and links of the machine as they were measured.
There are two limits. The first does all work once and shares it evenly among the cards.
The second also counts what the layout cannot avoid: copies and transfers. Between them
lies what another layout can save, above the second what better software can save.

Whatever has no sound limit is returned without one.
"""

from __future__ import annotations

from statistics import median
from typing import Any

from vap.analysis import hardware
from vap.analysis.parallel import baseline, forecast
from vap.analysis.parallel.layout import Plan

# The trace covers the start of the generation; further apart it is not typical.
MAX_UNLIKE = 0.10


def speeds(profile: dict[str, Any] | None) -> dict[str, float] | None:
    """What a healthy card and a healthy link of this machine reached in the test."""
    bench = (profile or {}).get("bench") or {}
    peak = (bench.get("peak_tops") or {}).get("bf16")
    if not profile or not peak:
        return None
    names = hardware.nodes(profile)
    bad = {node for fault in hardware.faults(profile) for node in fault["nodes"]}
    good = [i for i, node in enumerate(names) if node not in bad]
    if not good:
        return None
    table = hardware.copies(profile) or []
    links = [
        table[i][j] for i in good for j in good if i != j and table and table[i][j]
    ]
    return {
        "memory_gb_s": median(profile["compute"][i]["memory_gb_s"] for i in good),
        "tflops": median(peak[i] for i in good),
        # Cards on one CPU can be closer to each other; nothing beats the best link.
        "link_gb_s": max(links, default=0.0),
    }


def _attention(
    shape: dict[str, Any],
    layers: int,
    plan: Plan,
    requests: float,
    context: float,
    gb_s: float,
) -> tuple[float, float] | None:
    """Reading the keys and values of every running request once."""
    heads, size = shape.get("kv_heads"), shape.get("dtype_bytes")
    if not all((heads, size, shape.get("head_dim"), context)):
        return None
    types = shape.get("layer_types")
    full = types.count("full_attention") if types else layers
    whole = 2 * context * requests * full * heads * shape["head_dim"] * size
    ms = whole / gb_s / 1e6
    # A head cannot be split, so with more cards than heads several read the same one.
    copied = baseline.kv_heads(shape, plan.tp) / heads
    return ms / plan.cards, ms * copied / (plan.dp * plan.pp)


def _matrices(
    work: dict[str, Any],
    shape: dict[str, Any],
    a: int,
    plan: Plan,
    requests: float,
    speed: dict[str, float],
) -> tuple[float, float]:
    """Reading and multiplying every matrix whose shape is known."""

    def ms(weights: float, tokens: float) -> float:
        read = weights * shape["dtype_bytes"] / speed["memory_gb_s"] / 1e6
        return max(read, 2 * tokens * weights / speed["tflops"] / 1e9)

    machine = layout = 0.0
    for row in work["rows"]:
        if row["kind"] != "gemm" or not row["dims"]:
            continue
        wide, tall, rule = forecast._sizes(row, shape, a, 1)
        if rule == "unknown":
            continue
        machine += ms(row["calls"] * wide * tall, requests) / plan.cards
        wide, tall, _ = forecast._sizes(row, shape, a, plan.tp)
        # Every batch of a pipeline reads the matrices again, and so does every replica.
        layout += ms(row["calls"] * wide * tall, requests / plan.dp / plan.pp)
    return machine, layout


def _transfers(
    calls: list[str] | None,
    shape: dict[str, Any],
    layers: int,
    plan: Plan,
    requests: float,
    gb_s: float,
) -> float | None:
    """Bytes a card has to send or receive in the exchanges that vLLM really makes."""
    if plan.cards == 1:
        return 0.0
    if not gb_s or not all(shape.get(k) for k in ("hidden_size", "dtype_bytes")):
        return None
    tp, dp = plan.tp, plan.dp
    tokens = requests / dp * shape["hidden_size"] * shape["dtype_bytes"]
    total = 0.0
    if tp > 1 or (dp > 1 and shape.get("experts")):
        if not calls:
            return None
        for call in calls:
            dim, op = call.split()
            if dim == "tp":
                share = (tp - 1) / tp * tokens
                total += 2 * share if op == "all_reduce" else share
            else:
                group = dp if dim == "dp" else tp * dp
                total += (group - 1) / group * dp * tokens
        total *= layers / plan.pp
    if plan.pp > 1:
        # Hidden states and residual, each TP card its part.
        total += 2 * tokens / tp
    return total / gb_s / 1e6


def gap(
    base: dict[str, Any],
    target: dict[str, Any],
    speed: dict[str, float],
    tpot: float | None = None,
    pace: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    """Every part of the time per output token, measured in the target, with its limits,
    in ms. `base` is a traced TP run and only tells the shapes of the matrices. None if
    the target has no successive decode steps."""
    ledger, meta = forecast._ledger(target), target["meta"]
    bench, workload = meta.get("bench") or {}, meta.get("workload") or {}
    tpot = tpot or bench.get("tpot_ms_mean")
    work = (base["phases"].get("decode") or {}).get("work")
    shape = base["meta"].get("model_shape") or {}
    if not ledger or not tpot or not work or not shape.get("dtype_bytes"):
        return None
    plan = Plan.of(meta["topology"])
    layers = (meta.get("layout") or {}).get("num_layers") or 1
    requests = forecast._running(target) * plan.dp
    asked, made = (workload.get(f"--random-{x}-len") for x in ("input", "output"))
    asked, made = (x if isinstance(x, (int, float)) else 0 for x in (asked, made))

    kernels = target["phases"]["decode"]["per_token"]["kernels"]
    scale = sum(ledger[kind] for kind in forecast.COMPUTE) / sum(
        us for *_, us in kernels
    )
    parts: dict[str, float] = {}
    for kind, name, us in kernels:
        group = forecast._kernel_family(kind, name)
        parts[group] = parts.get(group, 0.0) + scale * us
    traced = sum(ledger.values())
    parts |= {
        "transfer": sum(ledger[k] for k in ("comm_xfer", "comm_unmatched", "pp_xfer")),
        "wait": ledger["comm_wait"],
        "bubble": ledger["bubble"] + ledger["between"],
        "idle": ledger["idle"] + ledger["overlap"],
    }
    if pace:
        parts |= {
            "pause": tpot - pace["usual"],
            "context": pace["usual"] - pace["early"],
            "rest": pace["early"] - traced,
        }
    else:
        parts["rest"] = tpot - traced

    exchanges = meta.get("exchanges") or {}
    reads = _attention(shape, layers, plan, requests, asked, speed["memory_gb_s"])
    moved = _transfers(
        exchanges.get("layer"), shape, layers, plan, requests, speed["link_gb_s"]
    )
    limits: dict[str, tuple[float, float] | None] = {
        "gemm": _matrices(
            work, shape, base["meta"]["topology"]["tp"], plan, requests, speed
        ),
        "attention": reads,
        "transfer": None if moved is None else (0.0, moved),
        "wait": (0.0, 0.0),
        "bubble": (0.0, 0.0),
        "idle": (0.0, 0.0),
    }
    if reads and made:
        # On average half of the output is part of the context as well.
        limits["context"] = tuple(ms * made / 2 / asked for ms in reads)
    shapeless = sum(
        row["us"] - row["hidden_us"]
        for row in work["rows"]
        if row["kind"] == "gemm" and not row["dims"]
    )
    early = pace["early"] if pace else bench.get("itl_ms_median")
    return {
        "measured_ms": tpot,
        "parts": {
            key: {"ms": ms, "limits": limits.get(key)} for key, ms in parts.items()
        },
        "shapeless_ms": shapeless / 1000,
        "requests": requests,
        "kv": forecast.kv_limit(meta),
        "exchanges": exchanges,
        "typical": not early or abs(traced / early - 1) <= MAX_UNLIKE,
        "traced_ms": traced,
        "itl_ms": early,
    }
