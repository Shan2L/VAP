"""Time of one collective from its size and the number of cards.

`bytes` is always the full tensor: the reduced one for all_reduce and broadcast,
the gathered output for all_gather, the input of one card for reduce_scatter and
all_to_all, the message itself for send_recv.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import Any

# Per card, on a ring: share of the tensor it sends, and messages one after another.
PRIMITIVES = {
    "all_reduce": (lambda p: 2 * (p - 1) / p, lambda p: 2 * (p - 1)),
    "all_gather": (lambda p: (p - 1) / p, lambda p: p - 1),
    "reduce_scatter": (lambda p: (p - 1) / p, lambda p: p - 1),
    "all_to_all": (lambda p: (p - 1) / p, lambda p: p - 1),
    "broadcast": (lambda p: 1.0, lambda p: p - 1),
    "send_recv": (lambda p: 1.0, lambda p: 1),
}

Points = list[tuple[float, float]]


def curves(profile: dict[str, Any], op: str) -> dict[int, Points]:
    """Measured (bytes, us) of one primitive by number of cards."""
    measured = (profile.get("collectives") or {}).get(op) or {}
    return {int(p): sorted(map(tuple, rows)) for p, rows in measured.items() if rows}


def fit(measured: dict[int, Points], op: str) -> tuple[float, float] | None:
    """Latency per message (us) and bandwidth (bytes/us) with the least relative error."""
    volume, rounds = PRIMITIVES[op]
    rows = [
        (rounds(p) / us, size * volume(p) / us)
        for p, points in measured.items()
        for size, us in points
    ]
    if len(rows) < 2:
        return None
    xx = sum(x * x for x, _ in rows)
    xy = sum(x * y for x, y in rows)
    yy = sum(y * y for _, y in rows)
    x, y = (sum(row[i] for row in rows) for i in (0, 1))
    det = xx * yy - xy * xy
    if det <= 1e-12 * xx * yy:
        return None
    latency, slowness = (x * yy - y * xy) / det, (y * xx - x * xy) / det
    if latency < 0:
        latency, slowness = 0.0, y / yy
    elif slowness <= 0:
        return None
    return latency, 1 / slowness


def interpolate(points: Points, size: float) -> float:
    sizes = [point[0] for point in points]
    if size <= sizes[0]:
        return points[0][1]
    if size >= sizes[-1]:
        return points[-1][1] * size / sizes[-1]
    index = bisect_right(sizes, size)
    (low, first), (high, second) = points[index - 1], points[index]
    share = math.log(size / low) / math.log(high / low)
    return first * (second / first) ** share


def time_us(profile: dict[str, Any], op: str, cards: int, size: float) -> float | None:
    """Measured time, interpolated in size; a fit when this card count was not measured."""
    if cards < 2 or op not in PRIMITIVES:
        return None
    measured = curves(profile, op)
    if cards in measured:
        return interpolate(measured[cards], size)
    model = fit(measured, op)
    if model is None:
        return None
    volume, rounds = PRIMITIVES[op]
    return rounds(cards) * model[0] + volume(cards) * size / model[1]


def ratio(
    op: str,
    base: int,
    target: int,
    size: float | None = None,
    profile: dict[str, Any] | None = None,
) -> tuple[float | None, str | None]:
    """How much longer the same collective takes on `target` cards than on `base`,
    and the basis: both card counts "measured", a "fit" of the measurements for
    both when one was not, or only the data volume of a "ring"."""
    if base < 2 or target < 2 or op not in PRIMITIVES:
        return None, None
    volume, rounds = PRIMITIVES[op]
    measured = curves(profile, op) if profile and size else {}
    if base in measured and target in measured:
        first, second = (interpolate(measured[p], size) for p in (base, target))
        return second / first, "measured"
    model = fit(measured, op)
    if model:
        first, second = (
            rounds(p) * model[0] + volume(p) * size / model[1] for p in (base, target)
        )
        return second / first, "fit"
    return volume(target) / volume(base), "ring"


def check(profile: dict[str, Any], op: str) -> dict[str, Any] | None:
    """Predict every card count from the others; the error an unmeasured one has."""
    measured = curves(profile, op)
    errors = []
    for cards, points in measured.items():
        others = {p: rows for p, rows in measured.items() if p != cards}
        reduced = {"collectives": {op: others}}
        for size, us in points:
            guess = time_us(reduced, op, cards, size)
            if guess:
                errors.append(abs(guess / us - 1))
    model = fit(measured, op)
    if model is None:
        return None
    return {
        "latency_us": model[0],
        "gb_s": model[1] / 1000,
        "median_error": sorted(errors)[len(errors) // 2] if errors else None,
        "worst_error": max(errors, default=None),
    }
