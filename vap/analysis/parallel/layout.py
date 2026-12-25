"""What every card has to do under TP, PP, DP, EP or a mix of them.

The unit is one round: every running request gets one token, which takes one pass of
its batch through all pipeline stages.

The rules follow vLLM 0.32. Without DP a mixture-of-experts layer ends in the
usual all-reduce, with or without expert parallelism. With DP every card gathers
the tokens of the other replicas, runs its part of the experts on all of them and
sends the results back with a reduce-scatter, also when expert parallelism is off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Plan:
    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: bool = False

    def __post_init__(self) -> None:
        if min(self.tp, self.pp, self.dp) < 1:
            raise ValueError("Parallel sizes must be positive")

    @property
    def cards(self) -> int:
        return self.tp * self.pp * self.dp

    @property
    def splits_tokens(self) -> bool:
        """The cards of one TP group share the tokens of an expert layer."""
        return self.ep and self.tp > 1 and self.dp > 1

    @property
    def token_group(self) -> int:
        """Cards that exchange the tokens of an expert layer."""
        return self.tp * self.dp if self.splits_tokens else self.dp

    @classmethod
    def of(cls, topology: dict[str, Any]) -> Plan:
        tp, pp, dp = (int(topology.get(key) or 1) for key in ("tp", "pp", "dp"))
        return cls(tp, pp, dp, int(topology.get("ep") or 1) > 1)


def valid_tp(tp: int, model: dict[str, int]) -> bool:
    if model.get("heads", tp) % tp:
        return False
    kv = model.get("kv_heads")
    return not kv or (tp % kv == 0 if tp > kv else kv % tp == 0)


def every(cards: int, model: dict[str, int]) -> list[Plan]:
    """All layouts that use exactly this many cards, as far as the model allows them.

    Simple ones come first and mixes of DP, TP and expert parallelism last, so that a
    layout that hangs the cards costs as few of the others as possible."""
    found = []
    experts = model.get("experts", 0)
    for tp in range(1, cards + 1):
        if cards % tp or not valid_tp(tp, model):
            continue
        for pp in range(1, cards // tp + 1):
            if cards // tp % pp or pp > model.get("layers", pp):
                continue
            dp = cards // tp // pp
            found.append(Plan(tp, pp, dp))
            if experts and tp * dp > 1 and experts % (tp * dp) == 0:
                found.append(Plan(tp, pp, dp, True))

    def order(plan: Plan) -> tuple:
        used = sum(size > 1 for size in (plan.tp, plan.pp, plan.dp))
        return plan.splits_tokens, used, plan.ep, -plan.tp, plan.pp

    return sorted(found, key=order)


def groups(plan: Plan, dim: str) -> list[list[int]]:
    """Which cards talk to each other. vLLM gives every replica the next cards, and
    inside a replica every stage the next ones."""
    tp, pp, dp = plan.tp, plan.pp, plan.dp

    def card(replica: int, stage: int, rank: int) -> int:
        return (replica * pp + stage) * tp + rank

    if dim == "tp":
        return [
            [card(d, s, t) for t in range(tp)] for d in range(dp) for s in range(pp)
        ]
    if dim == "pp":
        return [
            [card(d, s, t), card(d, s + 1, t)]
            for d in range(dp)
            for s in range(pp - 1)
            for t in range(tp)
        ]
    if plan.splits_tokens:
        return [
            [card(d, s, t) for d in range(dp) for t in range(tp)] for s in range(pp)
        ]
    return [[card(d, s, t) for d in range(dp)] for s in range(pp) for t in range(tp)]


def expert_excess(plan: Plan, tokens: float, per_token: int) -> float:
    """Extra load of the busiest card when whole experts sit on single cards.

    This is what evenly popular experts cause by chance alone; real experts are
    less even, so it is a lower bound."""
    group = plan.tp * plan.dp
    if not plan.ep or group < 2 or tokens <= 0:
        return 0.0
    picks = tokens * per_token
    return math.sqrt(2 * math.log(group) * (group - 1) / picks)


def exchanges(
    plan: Plan, batch: float, layers: int, shape: dict[str, Any]
) -> list[dict[str, Any]]:
    """Collectives per pass that a tensor-parallel run does not have. `bytes` is the
    full tensor, as in the machine test."""
    token = shape["hidden_size"] * shape["dtype_bytes"]
    rows = []

    def add(dim: str, op: str, role: str, count: float, cards: int, size: float):
        row = {"dim": dim, "op": op, "role": role, "count": count}
        rows.append({**row, "cards": cards, "bytes": size})

    if plan.pp > 1:
        # Hidden states and residual; every TP rank carries its part of them.
        add("pp", "send_recv", "stage", 2 * (plan.pp - 1), 2, batch * token / plan.tp)
        if plan.tp > 1:
            add("tp", "all_gather", "stage", 2 * (plan.pp - 1), plan.tp, batch * token)
    if plan.dp > 1 and shape.get("experts"):
        cards, everyone = plan.token_group, batch * plan.dp
        chosen = 8 * (shape.get("experts_per_token") or 8)
        add(
            "ep", "all_gather", "experts in", layers, cards, everyone * (token + chosen)
        )
        add("ep", "reduce_scatter", "experts out", layers, cards, everyone * token)
        if plan.splits_tokens:
            add("tp", "all_gather", "experts out", layers, plan.tp, batch * token)
    return rows
