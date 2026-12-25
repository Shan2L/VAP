"""Compute kernels of one decode step with the shapes they work on.

Decode steps replay a compiled graph, so their kernels carry no input shapes. A
prefill step runs the same layers one operator at a time and does carry them; the
all-reduces cut both into the same pieces, and inside a piece the n-th GEMM of
one is the n-th GEMM of the other. A graph may run branches on two streams at
once: the time the shorter one spends under the longer one is `hidden_us`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any, Sequence

Shapes = dict[int, list]


def _pieces(step: Any) -> list[list[Any]]:
    """Compute kernels between the collectives of the step, in time order."""
    pieces: list[list[Any]] = [[]]
    for kernel in step.kernels:
        if kernel.kind == "comm":
            pieces.append([])
        else:
            pieces[-1].append(kernel)
    return pieces


def _by_stream(piece: list[Any]) -> list[Any]:
    """The order in time between two streams changes from step to step, the order
    on each stream does not. The busier stream comes first."""
    busy: Counter[str] = Counter()
    for kernel in piece:
        busy[str(kernel.stream)] += kernel.duration
    return sorted(piece, key=lambda k: (-busy[str(k.stream)], str(k.stream), k.start))


def _hidden(piece: list[Any]) -> list[float]:
    """Time every kernel runs under one of a busier stream; `piece` is ordered by
    stream."""
    found, above, current = [], [], []
    for index, kernel in enumerate(piece):
        if index and kernel.stream != piece[index - 1].stream:
            above, current = above + current, []
        covered = end = 0.0
        for other in sorted(above, key=lambda k: k.start):
            low = max(other.start, kernel.start, end)
            high = min(other.end, kernel.end)
            if high > low:
                covered, end = covered + high - low, high
        found.append(covered)
        current.append(kernel)
    return found


def visible(step: Any) -> list[tuple[Any, float]]:
    """Every compute kernel of the step with the time it adds beside busier streams."""
    pieces = [_by_stream(piece) for piece in _pieces(step)]
    return [
        (kernel, kernel.duration - hidden)
        for piece in pieces
        for kernel, hidden in zip(piece, _hidden(piece), strict=True)
    ]


def _names(pieces: list[list[Any]]) -> tuple:
    return tuple(tuple(k.name for k in piece) for piece in pieces)


def reference(steps: Sequence[Any], shapes: Shapes, comms: int) -> Any | None:
    """The step with as many collectives as a decode step and the most shapes."""

    def known(step: Any) -> int:
        return sum(k.kind == "gemm" and k.external in shapes for k in step.kernels)

    usable = [s for s in steps if s.phase != "decode" and len(s.comms) == comms]
    best = max(usable, key=known, default=None)
    return best if best is not None and known(best) else None


def _dims(shape: list | None) -> list[list[int]]:
    """Tensor sizes without the leading one, which counts tokens."""
    return [list(dims[1:]) for dims in shape or [] if len(dims) > 1]


def _weights(shape: list | None) -> list[int] | None:
    """[input width, output width] of a matrix product."""
    matrices = [dims for dims in shape or [] if len(dims) == 2]
    if len(matrices) < 2 or matrices[0][1] != matrices[1][0]:
        return None
    return list(matrices[1])


def _piece_shapes(piece: list[Any], known: list[Any], shapes: Shapes) -> list:
    """Shape of every kernel of a decode piece, from the prefill piece."""
    named: dict[str, list[Any]] = defaultdict(list)
    for kernel in known:
        named["gemm" if kernel.kind == "gemm" else kernel.name].append(kernel)
    gemms = sum(kernel.kind == "gemm" for kernel in piece)
    seen: Counter[str] = Counter()
    found = []
    for kernel in piece:
        key = "gemm" if kernel.kind == "gemm" else kernel.name
        same = named.get(key) or []
        if key == "gemm" and len(same) != gemms:
            same = []
        index = min(seen[key], len(same) - 1)
        seen[key] += 1
        found.append(shapes.get(same[index].external) if same else None)
    return found


def table(
    decode: Sequence[Sequence[Any]], others: Sequence[Any], shapes: Shapes
) -> dict[str, Any] | None:
    """Kernels of a decode step grouped by name and shape: time and calls per step,
    mean over ranks. `decode` holds the steps of every rank, `others` all steps of
    the rank the shapes belong to."""
    every = [[_by_stream(p) for p in _pieces(s)] for g in decode for s in g]
    names = Counter(map(_names, every))
    if not names:
        return None
    usual = names.most_common(1)[0][0]
    steps = [pieces for pieces in every if _names(pieces) == usual]
    first = steps[0]
    source = reference(others, shapes, len(first) - 1)
    known = _pieces(source) if source is not None else [[] for _ in first]
    keys: list[tuple] = []
    for index, piece in enumerate(first):
        # Shapes are matched in time order, as the prefill step ran them.
        timed = sorted(piece, key=lambda k: k.start)
        matched = _piece_shapes(timed, known[index], shapes)
        by_kernel = {id(k): s for k, s in zip(timed, matched, strict=True)}
        found = [by_kernel[id(kernel)] for kernel in piece]
        attention = any(k.kind == "attention" for k in piece)
        gemm = 0
        for kernel, shape in zip(piece, found, strict=True):
            place = "last" if index and index == len(first) - 1 else ""
            if kernel.kind == "gemm":
                # The first product before an attention makes queries, keys and values.
                place = "qkv" if attention and not gemm else place
                gemm += 1
                dims = _weights(shape)
            else:
                dims = _dims(shape) or None
            text = None if dims is None else json.dumps(dims)
            keys.append((kernel.kind, kernel.name, place, text))
    rows: dict[tuple, dict[str, Any]] = {}
    for pieces in steps:
        kernels = [kernel for piece in pieces for kernel in piece]
        hidden = [us for piece in pieces for us in _hidden(piece)]
        for key, kernel, covered in zip(keys, kernels, hidden, strict=True):
            row = rows.setdefault(key, {"us": 0.0, "hidden_us": 0.0, "calls": 0.0})
            row["us"] += kernel.duration / len(steps)
            row["hidden_us"] += covered / len(steps)
            row["calls"] += 1 / len(steps)
    return {
        "steps": len(steps),
        "covered": len(steps) / sum(names.values()),
        "shapes_from": source.name if source is not None else None,
        "rows": sorted(
            (
                {
                    "kind": kind,
                    "name": name,
                    "place": place,
                    "dims": None if text is None else json.loads(text),
                    **row,
                }
                for (kind, name, place, text), row in rows.items()
            ),
            key=lambda row: -row["us"],
        ),
    }
