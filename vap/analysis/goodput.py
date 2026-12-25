"""Requests of the timed benchmark that kept both latency limits."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import fmean, median
from typing import Any

# A gap this many times the usual is a pause, not a decode step.
PAUSE = 1.6
EARLY = 100


def read(run_dir: Path) -> dict[str, Any] | None:
    """[first token s, ms per further token, output tokens] of every finished request."""
    try:
        bench = json.loads((run_dir / "vllm_bench.json").read_text(encoding="utf-8"))
        # Not every vLLM version writes the latency of the whole request.
        after = [sum(gaps) for gaps in bench["itls"]]
        rows = list(zip(bench["ttfts"], after, bench["output_lens"], strict=True))
        seconds, asked = float(bench["duration"]), int(bench["num_prompts"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if seconds <= 0 or asked < 1:
        return None
    requests = [
        [first, 1000 * rest / (tokens - 1) if tokens > 1 else 0.0, tokens]
        for first, rest, tokens in rows
        if tokens
    ]
    if not requests:
        return None
    return {"seconds": seconds, "asked": max(asked, len(rows)), "requests": requests}


def score(
    data: dict[str, Any], ttft_s: float | None, tpot_ms: float | None
) -> dict[str, float]:
    """Tokens per second of the requests within the limits. A failed request misses."""
    late = slow = kept = tokens = 0
    for first, each, count in data["requests"]:
        over = bool(ttft_s and first > ttft_s), bool(tpot_ms and each > tpot_ms)
        late += over[0]
        slow += over[1]
        if not any(over):
            kept += 1
            tokens += count
    asked = data["asked"]
    return {
        "tok_s": tokens / data["seconds"],
        "share": kept / asked,
        "late": late / asked,
        "slow": slow / asked,
    }


def quantile(data: dict[str, Any], which: int, share: float) -> float:
    """First token s (0) or ms per further token (1) that this share of requests keeps."""
    values = sorted(row[which] for row in data["requests"])
    return values[max(0, math.ceil(share * len(values)) - 1)]


def pace(run_dir: Path) -> dict[str, float] | None:
    """How the time between two tokens of a request develops, ms.

    `usual` leaves out long pauses, in which prompts of other requests were computed or the
    request was preempted. `early` is the usual time while the context is still short,
    which is when a trace is taken."""
    try:
        bench = json.loads((run_dir / "vllm_bench.json").read_text(encoding="utf-8"))
        rows = [[1000 * gap for gap in gaps] for gaps in bench["itls"] if gaps]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    gaps = [gap for row in rows for gap in row]
    if not gaps:
        return None
    limit = PAUSE * median(gaps)
    early = [gap for row in rows for gap in row[:EARLY] if gap <= limit]
    usual = [gap for gap in gaps if gap <= limit]
    return {"usual": fmean(usual), "early": fmean(early)} if early else None
