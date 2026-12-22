"""TP barrier sensitivity in retained steps, using only rank-local intervals."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import fmean, median

LIMIT = 32
NOTE = (
    "Modeled TP barrier shift, not a measured speedup. Assumes equal work, fixed gaps and transfer time. "
    "The two estimates align either previous or current collective finishes. Never sum across groups or kernels."
)


def _isolated(kernels):
    """Reject a target overlapped by any other activity on its rank."""
    end = float("-inf")
    active = [k for k in kernels if k.duration > 0]
    for i, k in enumerate(active):
        if k.start >= end and (i + 1 == len(active) or active[i + 1].start >= k.end):
            yield id(k)
        end = max(end, k.end)


def simulate(ready, comm, durations, rule):
    """Move all eligible outliers together, allowing the limiting rank to change."""
    cuts = []
    for i, value in enumerate(durations):
        ref = median(durations[:i] + durations[i + 1 :])
        diff = value - ref
        cuts.append(
            diff
            if ref > 0 and diff >= max(rule["floor_us"], ref * rule["min_excess"])
            else 0.0
        )

    def shift(values):
        return max(values) - max(v - cut for v, cut in zip(values, cuts, strict=True))

    # Under a common finish, arrival is minus local collective duration up
    # to an unknown common constant. That constant cancels in the max delta.
    a = shift(ready)
    b = shift([-v for v in comm])
    return max(cuts), a, b, min(a, b)


class Totals:
    def __init__(self):
        self.seen = 0
        self.rejected = Counter()
        self.sampled = set()
        self.support = set()
        self.n = 0
        self.hits = 0
        self.raw = self.a = self.b = self.paired = 0.0
        self.sums = Counter()
        self.inferred = False
        self.example = None

    def add(self, step, result, pairs, pred, ordinal, inferred, include_events):
        self.n += 1
        raw, a, b, both = result
        self.raw += raw
        self.a += a
        self.b += b
        self.paired += both
        self.inferred |= inferred
        self.sampled.add(step)
        if both > 0:
            self.support.add(step)
            self.hits += 1
        for r, _ in pairs:
            self.sums[r] += pred[r].duration
        if include_events and (
            self.example is None
            or both > self.example["paired_us"]
            or (both == self.example["paired_us"] == 0 and raw > self.example["raw_us"])
        ):
            rank = max(pred, key=lambda r: pred[r].duration)
            self.example = dict(
                step=step,
                ordinal=ordinal,
                rank=rank,
                event_id=pred[rank].event_id,
                paired_us=both,
                raw_us=raw,
                details=dict(
                    dim="tp",
                    op="all_reduce",
                    ordinal=ordinal,
                    inferred=inferred,
                    events=[[r, k.event_id, round(k.duration, 3)] for r, k in pairs],
                    predecessors=[
                        [r, pred[r].event_id, round(pred[r].duration, 3)]
                        for r, _ in pairs
                    ],
                ),
            )

    def report(self, steps, step_us):
        def avg(total):
            return round(total / steps, 3) if self.n else None

        sample = dict(self.example) if self.example else None
        if sample:
            for key in ("paired_us", "raw_us"):
                sample[key] = round(sample[key], 3)
        return dict(
            steps=steps,
            step_us=round(step_us, 3),
            eligible=self.n,
            seen=self.seen,
            skipped=dict(self.rejected),
            sampled_steps=len(self.sampled),
            supported_steps=len(self.support),
            both_count=self.hits,
            raw_us=avg(self.raw),
            previous_us=avg(self.a),
            current_us=avg(self.b),
            paired_us=avg(self.paired),
            step_pct=(
                round(100 * self.paired / steps / step_us, 5)
                if self.n and step_us > 0
                else None
            ),
            rank_mean_us=[
                [r, round(v / self.n, 3)] for r, v in sorted(self.sums.items())
            ],
            inferred=self.inferred,
            example=sample,
        )


class BarrierImpact:
    """Aggregate per name and communicator. Keep ordinal data for drill-down."""

    def __init__(self):
        self.totals = defaultdict(Totals)
        self.positions = defaultdict(Totals)
        self.step_times = defaultdict(float)
        self.steps = 0

    def observe(self, group, ranks, records, previous, rule):
        self.steps += 1
        steps = {r.rank: s for r, s in zip(ranks, group, strict=True)}
        # Reuse the already matched collectives. Require adjacent ordinals
        # so that a dropped or mismatched collective breaks the chain.
        anchors = {}
        isolated = {}
        for r, s in steps.items():
            self.step_times[r] += s.end - s.start
        for row in records:
            if row["dim"] != "tp" or row["op"] != "all_reduce":
                continue
            pairs = row["members"]
            members = tuple(r for r, _ in pairs)
            n = row["ordinal"]
            anchors[members, n] = dict(pairs)
            if len(members) < 2 or len(set(members)) != len(members):
                continue
            pred = {r: previous.get(id(k)) for r, k in pairs}
            if any(p is None or p.duration <= 0 for p in pred.values()):
                continue
            names = {p.name for p in pred.values()}
            if len(names) != 1:
                continue
            name = names.pop()
            if len(name) > 256:
                continue
            totals = (
                self.totals[name, members],
                self.positions[name, members, n, pairs[0][1].nelems],
            )
            for t in totals:
                t.seen += 1
            before = anchors.get((members, n - 1))
            reason = None
            if not before:
                reason = "no_anchor"
            else:
                for r, k in pairs:
                    p = pred[r]
                    anchor = before[r]
                    if (
                        k.duration <= 0
                        or anchor.duration <= 0
                        or anchor.stream is None
                        or not anchor.stream == p.stream == k.stream
                        or not (
                            steps[r].start
                            <= anchor.start
                            < anchor.end
                            <= p.start
                            < p.end
                            <= k.start
                            < k.end
                            <= steps[r].end
                        )
                    ):
                        reason = "broken_chain"
                        break
                    if r not in isolated:
                        isolated[r] = set(_isolated(steps[r].kernels))
                    if id(p) not in isolated[r]:
                        reason = "overlap"
                        break
            if reason:
                for t in totals:
                    t.rejected[reason] += 1
                continue
            result = simulate(
                [k.start - before[r].end for r, k in pairs],
                [k.duration for _, k in pairs],
                [pred[r].duration for r, _ in pairs],
                rule,
            )
            inferred = any(not k.group or not before[r].group for r, k in pairs)
            for t in totals:
                t.add(self.steps, result, pairs, pred, n, inferred, t is totals[0])

    def summary(self, signals):
        def report(t, members):
            return t.report(
                self.steps, fmean(self.step_times[r] for r in members) / self.steps
            )

        for s in signals:
            if s["kind"] != "predecessor":
                continue
            d = s["details"]
            if d["dim"] != "tp" or d["op"] != "all_reduce":
                continue
            key = (s["source"]["name"], tuple(d["members"]))
            slot = self.positions.get((*key, d["ordinal"], d["nelems"]))
            if slot:
                d["impact"] = dict(
                    slot=report(slot, key[1]), kernel=report(self.totals[key], key[1])
                )
        rows = [
            dict(kernel=k, members=list(m), **report(t, m))
            for (k, m), t in self.totals.items()
            if t.raw > 0
        ]
        rows.sort(
            key=lambda r: (
                -r["paired_us"],
                -r["supported_steps"],
                -r["raw_us"],
                r["kernel"],
            )
        )
        return dict(note=NOTE, count=len(rows), items=rows[:LIMIT])
