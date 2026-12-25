"""Which measured layout answers most under every pair of latency limits.

The limits form a grid: the longest wait for the first token against the longest time per
further token. A cell belongs to the layout with the most tokens per second from requests
within both limits, at the best load that was measured, if enough of its requests keep them.
Every cell is judged at its stricter corner, so what holds there holds everywhere in it.
"""

from __future__ import annotations

from bisect import bisect_left
from itertools import accumulate
from operator import add
from typing import Any

from vap.analysis import goodput

SIZE = (96, 64)
# A patch without a square of this many cells is no wider than what a repeat moves.
THIN = 5
# It goes to a neighbour of at least this share of its speed.
CLOSE = 0.95

Grid = list[list[float]]


def _edges(low: float, high: float, count: int) -> list[float]:
    """Lower ends of cells of equal ratio, as waits reach from parts of a second to minutes."""
    return [low * (high / low) ** (i / count) for i in range(count)]


def _within(rows: list, xs: list[float], ys: list[float]) -> tuple[Grid, Grid]:
    """Requests and their tokens within the limits of every cell."""
    count = [[0] * len(xs) for _ in ys]
    tokens = [[0] * len(xs) for _ in ys]
    for first, each, made in rows:
        i, j = bisect_left(xs, first), bisect_left(ys, each)
        if i < len(xs) and j < len(ys):
            count[j][i] += 1
            tokens[j][i] += made
    for grid in (count, tokens):
        for j, row in enumerate(grid):
            grid[j] = list(accumulate(row))
            if j:
                grid[j] = list(map(add, grid[j], grid[j - 1]))
    return count, tokens


def _rates(
    runs: list[dict[str, Any]], need: float, share: int, xs: list, ys: list
) -> Grid:
    """Tokens per second in every cell, 0 where a repeat misses the wanted share."""
    found = [(run, *_within(run["requests"], xs, ys)) for run in runs]
    return [
        [
            (
                sum(tokens[j][i] / run["seconds"] for run, _, tokens in found)
                / len(runs)
                / share
                if all(
                    count[j][i] >= max(1, need * run["asked"])
                    for run, count, _ in found
                )
                else 0.0
            )
            for i in range(len(xs))
        ]
        for j in range(len(ys))
    ]


def _range(
    points: dict[int, list[dict]], which: int, need: float, best: set[int]
) -> tuple:
    """From where nothing keeps the limit to where none of the best is held back by it."""

    def at(index: int, share: float) -> float:
        return max(goodput.quantile(run, which, share) for run in points[index])

    low = min(at(index, need) for index in points)
    high = max(at(index, 0.99) for index in best)
    return max(0.8 * low, 0.001), max(1.12 * high, 1.5 * low, 0.002)


def _patches(cells: list[list[int]]) -> list[list[tuple[int, int]]]:
    """Connected cells of the same layout."""
    seen, found = set(), []
    for j, row in enumerate(cells):
        for i, kind in enumerate(row):
            if (j, i) in seen or kind < 0:
                continue
            seen.add((j, i))
            patch = [(j, i)]
            for y, x in patch:
                for near in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    inside = 0 <= near[0] < len(cells) and 0 <= near[1] < len(row)
                    if inside and near not in seen and cells[near[0]][near[1]] == kind:
                        seen.add(near)
                        patch.append(near)
            found.append(patch)
    return found


def _wide(patch: list[tuple[int, int]]) -> bool:
    """Whether a square of `THIN` cells fits into it."""
    side: dict[tuple[int, int], int] = {}
    for j, i in sorted(patch):
        side[j, i] = 1 + min(
            side.get(at, 0) for at in ((j - 1, i), (j, i - 1), (j - 1, i - 1))
        )
    return max(side.values()) >= THIN


def _merge(cells: list[list[int]], rates: dict[int, Grid]) -> None:
    """Give strips that are too thin to rely on to the largest layout close to them."""
    patches = _patches(cells)
    size = dict.fromkeys(rates, 0)
    for patch in filter(_wide, patches):
        size[cells[patch[0][0]][patch[0][1]]] += len(patch)
    for patch in patches:
        if _wide(patch):
            continue
        for j, i in patch:
            top = CLOSE * rates[cells[j][i]][j][i]
            near = [k for k in rates if size[k] and rates[k][j][i] >= top]
            cells[j][i] = max(near, key=size.__getitem__, default=cells[j][i])


def build(
    points: dict[int, list[dict[str, Any]]],
    cards: dict[int, int],
    need: float,
    best: set[int],
    layouts: dict[int, Any],
) -> dict[str, Any] | None:
    """`points` holds the requests of the repeats of each configuration by its index,
    `cards` what its speed is divided by, `best` those that nothing beats. Those with the
    same entry in `layouts` differ in their load only and share a region."""
    if not points or not best:
        return None
    ranges = [_range(points, which, need, best) for which in (0, 1)]
    xs, ys = (_edges(*span, count) for span, count in zip(ranges, SIZE))
    single = {i: _rates(runs, need, cards[i], xs, ys) for i, runs in points.items()}
    members = {
        key: [i for i in points if layouts[i] == key] for key in layouts.values()
    }
    members = {min(group): group for group in members.values()}
    rates = {
        k: [list(map(max, *rows, rows[0])) for rows in zip(*(single[i] for i in group))]
        for k, group in members.items()
    }
    cells = []
    for j in range(len(ys)):
        tops = [max(rates, key=lambda k: rates[k][j][i]) for i in range(len(xs))]
        cells.append([k if rates[k][j][i] else -1 for i, k in enumerate(tops)])
    _merge(cells, rates)
    size = {k: sum(row.count(k) for row in cells) for k in rates}
    regions = []
    for k in sorted(size, key=size.__getitem__, reverse=True):
        if size[k]:
            tops = {i: max(map(max, single[i])) for i in members[k]}
            top = max(tops, key=tops.__getitem__)
            regions.append(
                {"id": k, "points": members[k], "point": top, "tok_s": tops[top]}
            )
    return {
        "ttft_s": ranges[0],
        "tpot_ms": ranges[1],
        "cells": cells,
        "regions": regions,
    }
