"""Bill of the throughput gap between two runs, in milliseconds.

The timed benchmark says how large the gap is; the trace only says where it
sits. Whatever the trace does not cover stays visible as "unexplained".
"""

from __future__ import annotations

from typing import Any

from vap.analysis import runtime

# Bill line -> trace categories it adds up.
LINES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("comm_xfer", ("comm_xfer", "comm_unmatched", "pp_xfer")),
    ("comm_wait", ("comm_wait",)),
    ("moe", ("moe",)),
    ("linear", ("linear",)),
    ("attention", ("attention",)),
    ("gemm", ("gemm",)),
    ("other", ("other", "memcpy", "overlap")),
    ("bubble", ("bubble",)),
    ("idle", ("idle",)),
)
LABELS = {
    "comm_xfer": "Communication transfer",
    "comm_wait": "Waiting for peer GPUs",
    "moe": "MoE experts and routing",
    "linear": "Linear attention",
    "attention": "Attention",
    "gemm": "GEMM",
    "other": "Other compute",
    "bubble": "Pipeline bubble",
    "idle": "Idle GPU",
    "stalls": "Pauses between tokens (prefill of other requests)",
    "unexplained": "Unexplained (timed minus trace)",
}
CLOSURE_TOLERANCE = 0.05
LOAD_LABELS = {
    "kv_tokens": "KV cache sizes differ",
    "kv_blocked": "requests waited for a full KV cache",
    "preemptions": "requests were preempted",
}
# Recorded in the layout itself, or without effect on a single machine.
NOT_A_FACTOR = {
    "distributed_cfg",
    "model_cfg",
    "container.mounts",
    "-tp",
    "-pp",
    "-dp",
    "--tensor-parallel-size",
    "--pipeline-parallel-size",
    "--data-parallel-size",
}


def request_time(header: dict[str, Any]) -> dict[str, float] | None:
    """Mean life of one request, and the throughput it implies when every
    finished request is replaced at once."""
    bench, concurrency = header.get("bench") or {}, header.get("concurrency")
    keys = ("output_tok_s", "ttft_ms_mean", "tpot_ms_mean", "requests", "generated")
    if not concurrency or not all(bench.get(key) for key in keys):
        return None
    tokens = bench["generated"] / bench["requests"]
    decode = (tokens - 1) * bench["tpot_ms_mean"]
    total = bench["ttft_ms_mean"] + decode
    implied = 1000 * concurrency * tokens / total
    return {
        "first_token_ms": bench["ttft_ms_mean"],
        "decode_ms": decode,
        "total_ms": total,
        "closure": implied / bench["output_tok_s"],
    }


def token_time(header: dict[str, Any], round_us: dict[str, float]) -> dict | None:
    """The timed mean time per output token, split with the trace."""
    bench = header.get("bench") or {}
    mean, median = bench.get("tpot_ms_mean"), bench.get("itl_ms_median")
    if not mean or not median:
        return None
    lines = {name: sum(round_us[c] for c in members) / 1000 for name, members in LINES}
    traced = sum(lines.values())
    return {**lines, "stalls": mean - median, "unexplained": median - traced}


def _calls(rows: list[dict[str, Any]], side: str) -> dict[str, float] | None:
    items = [row[side] for row in rows if row[side]]
    count = sum(item["count"] for item in items)
    if not count:
        return None
    return {
        "count": count,
        "xfer_us": sum(i["count"] * i["xfer_us"] for i in items) / count,
        "wait_us": sum(i["count"] * i["wait_us"] for i in items) / count,
    }


def factors(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """Everything that was set differently; the gap belongs to one of these
    only when the list has a single entry."""
    left, right = a.get("deployment") or {}, b.get("deployment") or {}
    first, second = a.get("facts") or {}, b.get("facts") or {}
    rows, variables = [], []
    if a.get("parallel") != b.get("parallel"):
        rows.append({"key": "parallel", "a": a["parallel"], "b": b["parallel"]})
    known = first.get("runner") and second.get("runner")
    if known and first["runner"] != second["runner"]:
        rows.append({"key": "runner", "a": first["runner"], "b": second["runner"]})
    for key in sorted(left.keys() | right.keys()):
        if key in NOT_A_FACTOR or (key == "runner" and known):
            continue
        x, y = left.get(key), right.get(key)
        if key == "devices" and a.get("gpus") != b.get("gpus"):
            continue
        if x != y:
            if key.startswith("env."):
                variables.append(key[4:])
                continue
            readable = key.startswith("--max") or key in ("image_tag", "image_name")
            if key == "devices":
                x, y = (sorted(d.rsplit("/", 1)[-1] for d in v or []) for v in (x, y))
                if x == y:
                    continue
                readable = True
            row = {"key": key}
            rows.append(row | {"a": x, "b": y} if readable else row)
    if variables:
        rows.append({"key": "environment", "names": variables})
    return rows


def build(
    a: dict[str, Any],
    b: dict[str, Any],
    decode: dict[str, Any] | None,
    hardware: dict[str, dict | None] | None = None,
) -> dict[str, Any] | None:
    """Bill from run A to run B; None without two timed benchmarks."""
    requests = {"a": request_time(a), "b": request_time(b)}
    if decode is None or not all(requests.values()):
        return None
    tokens = {
        side: token_time(header, decode["round"][side])
        for side, header in (("a", a), ("b", b))
    }
    if not all(tokens.values()):
        return None
    lines = [
        {
            "key": key,
            "a": tokens["a"][key],
            "b": tokens["b"][key],
            "delta": tokens["b"][key] - tokens["a"][key],
        }
        for key in tokens["a"]
        if tokens["a"][key] or tokens["b"][key]
    ]
    lines.sort(key=lambda line: (line["key"] == "unexplained", -abs(line["delta"])))
    gap = b["bench"]["tpot_ms_mean"] - a["bench"]["tpot_ms_mean"]
    unexplained = tokens["b"]["unexplained"] - tokens["a"]["unexplained"]
    return {
        "output_tok_s": {
            side: header["bench"]["output_tok_s"]
            for side, header in (("a", a), ("b", b))
        },
        "requests": requests,
        "closed": all(
            abs(row["closure"] - 1) <= CLOSURE_TOLERANCE for row in requests.values()
        ),
        "tpot_ms": {"a": a["bench"]["tpot_ms_mean"], "b": b["bench"]["tpot_ms_mean"]},
        "gap_ms": gap,
        "lines": lines,
        "covered": 1 - abs(unexplained / gap) if gap else None,
        "calls": {
            side: _calls(decode.get("collectives") or [], side) for side in ("a", "b")
        },
        "factors": factors(a, b),
        "hardware": hardware or {"a": None, "b": None},
        "facts": {"a": a.get("facts") or {}, "b": b.get("facts") or {}},
        # Another layout has another KV size by design; only a full cache matters then.
        "load": [
            key
            for key in runtime.differences(a.get("facts") or {}, b.get("facts") or {})
            if key != "kv_tokens" or a.get("parallel") == b.get("parallel")
        ],
    }


def markdown(bill: dict[str, Any] | None) -> list[str]:
    if not bill:
        return []
    speed, requests = bill["output_tok_s"], bill["requests"]
    lines = [
        "",
        "## Gap bill (timed benchmark, split with the trace)",
        "",
        f"Output throughput {speed['a']:.1f} -> {speed['b']:.1f} tok/s. Mean request: "
        f"first token {requests['a']['first_token_ms'] / 1000:.2f} -> "
        f"{requests['b']['first_token_ms'] / 1000:.2f} s, remaining tokens "
        f"{requests['a']['decode_ms'] / 1000:.2f} -> "
        f"{requests['b']['decode_ms'] / 1000:.2f} s.",
        "",
    ]
    if not bill["closed"]:
        lines += [
            "**Warning:** these request times do not reproduce the measured throughput "
            f"(A {requests['a']['closure']:.1%}, B {requests['b']['closure']:.1%}); "
            "requests were queued or the load was not steady.",
            "",
        ]
    lines += ["| Per output token | A ms | B ms | B - A ms |", "|---|---:|---:|---:|"]
    lines += [
        f"| {LABELS[line['key']]} | {line['a']:.2f} | {line['b']:.2f} "
        f"| {line['delta']:+.2f} |"
        for line in bill["lines"]
    ]
    lines += [
        f"| **Mean TPOT** | {bill['tpot_ms']['a']:.2f} | {bill['tpot_ms']['b']:.2f} "
        f"| {bill['gap_ms']:+.2f} |",
        "",
    ]
    if bill["load"]:
        lines += [
            "**Warning:** the load inside vLLM was not the same: "
            + "; ".join(LOAD_LABELS[key] for key in bill["load"])
            + ". These runs are not repeats of each other.",
            "",
        ]
    for side, state in bill["hardware"].items():
        name = f"Cards of {side.upper()}"
        if not state:
            lines += [f"{name}: not measured, a hardware fault is possible.", ""]
            continue
        found = [
            f"{' + '.join(row['nodes'])} {row['kind'].replace('_', ' ')}"
            for row in state["faults"]
        ]
        text = f"{name} (measured {state['measured']}): "
        text += "; ".join(found) or "no fault found"
        if state["slow_link_ms"]:
            text += f"; slow links cost about {state['slow_link_ms']:.2f} ms per token"
        lines += [text + ".", ""]
    names = [row["key"] for row in bill["factors"]]
    if len(names) > 1:
        lines.append(
            f"{len(names)} settings differ ({', '.join(names)}), so the bill shows where "
            "the time goes, not which setting caused it."
        )
    elif names:
        lines.append(f"Only one setting differs: {names[0]}.")
    return lines
