"""Where one GPU's time goes in a single run, by category, kernel and layer."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from vap.analysis import attribution as ta

MAX_KERNELS = 200


def _values(values: dict[str, float], scale: float = 1.0) -> dict[str, float]:
    return {key: round(values[key] * scale, 3) for key in ta.CATEGORIES}


def _kernels(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: -row["us"])
    return {
        "kernels": [
            {**row, "us": round(row["us"], 3), "calls": round(row["calls"], 3)}
            for row in rows[:MAX_KERNELS]
        ],
        "kernel_names": len(rows),
        "omitted_us": round(sum(row["us"] for row in rows[MAX_KERNELS:]), 3),
    }


def phase_breakdown(result: dict[str, Any], phase: str) -> dict[str, Any]:
    data = result["phases"][phase]
    scale = ta.steps_per_round(result, phase)
    return {
        "unit": "token" if scale != 1 else "step",
        "values": _values(data["mean"][ta.STEP_KEY], scale),
        "layers": [
            {"label": label, "values": _values(data["mean"][label], scale)}
            for label in data["segments"]
        ],
        **_kernels(
            [
                {
                    "name": row["name"],
                    "kind": row["kind"],
                    "us": row["us_per_step"] * scale,
                    "calls": row["calls_per_step"] * scale,
                }
                for row in data["kernels"]
            ]
        ),
    }


def source_breakdown(steps: Sequence[ta.Step]) -> dict[str, Any]:
    """Mean over ranks of the whole capture, for traces without step markers."""
    totals = dict.fromkeys(ta.CATEGORIES, 0.0)
    stats: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0])
    for step in steps:
        values = ta.attribute_interval(
            ta.step_intervals(step, {}, {}), step.start, step.end
        )
        for key, value in values.items():
            totals[key] += value
        for kernel in step.kernels:
            row = stats[(kernel.kind, kernel.name)]
            row[0] += kernel.duration
            row[1] += 1
    scale = 1 / len(steps)
    return {
        "unit": "trace",
        "values": _values(totals, scale),
        "layers": [],
        **_kernels(
            [
                {"name": name, "kind": kind, "us": us * scale, "calls": calls * scale}
                for (kind, name), (us, calls) in stats.items()
            ]
        ),
    }
