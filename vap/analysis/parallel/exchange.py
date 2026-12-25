"""What the unnamed collectives of a trace are.

vLLM calls RCCL itself for most exchanges, and those kernels carry neither a name nor a
group. Which exchange comes when depends on the layout, the model and the version of vLLM.
So every way that was read in the source is only a candidate here, and it is used only if
the number of kernels per decode step fits. Otherwise the kernels stay unknown.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

# What `vLLM is using ...` prints for expert layers with replicas, see `run_facts`.
GATHER_SCATTER = "AgRsAll2AllManager"
UNKNOWN = "unknown"
# Decode steps of the trace that have to fit. While one replica computes prompts the token
# counts differ, and vLLM then splits an exchange into more calls. Those steps stay unknown.
MIN_FITTING = 0.9
# Transfers between replicas have no peer in the same trace set. This share of the fastest
# ones shows the transfer alone; whatever takes longer waited for a peer.
FASTEST = 0.05

Call = tuple[str, str]


@dataclass(frozen=True)
class Way:
    """The exchanges of one pass through a stage, in order."""

    name: str
    layer: tuple[Call, ...]
    first: tuple[Call, ...] = ()
    last: tuple[Call, ...] = ()

    def calls(self, layers: int, is_first: bool, is_last: bool) -> list[Call]:
        return [
            *(self.first if is_first else ()),
            *self.layer * layers,
            *(self.last if is_last else ()),
        ]


def ways(topology: Any, manager: str | None) -> list[Way]:
    """Every known way of vLLM 0.32 and 0.35 to run expert layers in this layout."""
    tp, dp, ep = topology.tp, topology.dp, topology.ep > 1
    reduce = ("tp", "all_reduce")
    start = (reduce,) if tp > 1 else ()
    if dp == 1:
        # Expert parallelism alone changes nothing: the late all-reduce adds up all parts.
        return [Way("all_reduce", (reduce, reduce), start)] if tp > 1 else []
    if manager is None and not ep:
        # Replicas of a dense model never meet, and vLLM names no manager for them.
        return [Way("all_reduce", (reduce, reduce), start)] if tp > 1 else []
    if manager != GATHER_SCATTER:
        return []
    found = []
    if tp == 1:
        swap = (("dp", "all_gather"), ("dp", "reduce_scatter"))
        found.append(Way("gather_scatter", swap))
    elif not ep:
        swap = (("dp", "all_gather"), ("dp", "reduce_scatter"))
        found.append(Way("gather_scatter", (reduce, *swap, reduce), start))
    else:
        # The tokens are also split over the TP cards.
        swap = (("ep", "all_gather"), ("ep", "reduce_scatter"))
        gather, scatter = ("tp", "all_gather"), ("tp", "reduce_scatter")
        found.append(Way("split_experts", (reduce, *swap, gather), start))
        if topology.pp == 1:
            found.append(Way("split_all", (gather, scatter, *swap), start, (gather,)))
    return found


def _unnamed(step: Any) -> list[Any]:
    kernels = [k for k in step.comms if k.collective is None]
    return sorted(kernels, key=lambda kernel: kernel.start)


def name(
    ranks: Sequence[Any],
    topology: Any,
    layers_of: Sequence[int],
    manager: str | None = None,
) -> dict[str, Any]:
    """Give the unnamed kernels their operation and dimension. `layers_of` holds the
    decoder layers of every stage. A step can hold several passes: a replica without
    requests runs empty ones."""
    steps = [
        (topology.stage(rank.rank), step, _unnamed(step))
        for rank in ranks
        for step in rank.steps
        if step.complete and step.phase == "decode"
    ]
    steps = [row for row in steps if row[2]]
    options = ways(topology, manager)
    if not steps or (topology.dp == 1 and not options):
        return {"way": None, "fitting": None, "steps": len(steps), "manager": manager}

    def orders(way: Way) -> list[list[Call]]:
        end = topology.pp - 1
        return [way.calls(n, i == 0, i == end) for i, n in enumerate(layers_of)]

    shares = {}
    for way in options:
        order = orders(way)
        fits = sum(
            bool(order[stage]) and len(found) % len(order[stage]) == 0
            for stage, _, found in steps
        )
        shares[way] = fits / len(steps)
    fitting = [way for way in options if shares[way] >= MIN_FITTING]
    chosen = fitting[0] if len(fitting) == 1 else None
    order = orders(chosen) if chosen else None
    result = {
        "way": chosen.name if chosen else None,
        "fitting": max(shares.values(), default=None),
        "steps": len(steps),
        "layer": [f"{dim} {op}" for dim, op in chosen.layer] if chosen else None,
        "manager": manager,
    }
    if topology.dp == 1:
        # Unnamed kernels can only be all-reduces of the TP cards.
        return result
    floors: dict[tuple, list[Any]] = defaultdict(list)
    for rank in ranks:
        stage = topology.stage(rank.rank)
        for step in rank.steps:
            found = _unnamed(step)
            calls = order[stage] if order else []
            known = calls and len(found) % len(calls) == 0
            for index, kernel in enumerate(found):
                if not known:
                    kernel.dim = UNKNOWN
                    continue
                kernel.dim, kernel.called = calls[index % len(calls)]
                if kernel.dim in ("dp", "ep"):
                    floors[step.name, kernel.dim, kernel.called].append(kernel)
    for kernels in floors.values():
        times = sorted(kernel.duration for kernel in kernels)
        fastest = times[int(FASTEST * len(times))]
        for kernel in kernels:
            kernel.floor = min(fastest, kernel.duration)
    return result
