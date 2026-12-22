"""Screen complete, retained steps for repeatable performance signals.

All quantities are local GPU durations, in us. Never rank arrivals across
devices, add these metrics as losses, or infer dependency from stream order.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from statistics import median
from typing import Any

from vap.analysis.impact import BarrierImpact

# Heuristics, not hardware limits. Persist the rules with the evidence.
RULES = {
    "wait": {"floor_us": 20, "min_share": 0.25},
    "compute": {"floor_us": 20, "min_excess": 0.10},
    "exposed": {"floor_us": 20, "min_step_share": 0.10, "max_hidden": 0.20},
    "predecessor": {"floor_us": 5, "min_excess": 0.25},
}
PER_KIND = 3
MAX_PER_KIND = 128


def _event(rank, k):
    return {
        "rank": rank,
        "event_id": k.event_id,
        "stream": k.stream,
        "name": k.name[:256],
        "duration_us": round(k.duration, 3),
    }


def _union(ranges):
    result = []
    for a, b in sorted(ranges):
        if a >= b:
            continue
        if not result or result[-1][1] < a:
            result.append((a, b))
        else:
            result[-1] = (result[-1][0], max(result[-1][1], b))
    return result


def _exposure(step, matched, computing):
    """Union matched collectives and subtract compute coverage on this rank.

    Also find the single member with the most uncovered time for inspection.
    That member is only an example; concurrent collectives contribute once.
    """
    if not matched:
        return None

    def clipped(k):
        return max(k.start, step.start), min(k.end, step.end)

    windows = _union(clipped(k) for k in matched)
    covered = _union(clipped(k) for k in computing)
    if not windows:
        return None
    # Prefix integral of compute occupancy for O(log n) overlap queries.
    ends = [b for _, b in covered]
    prefix = [0.0]
    for lo, hi in covered:
        prefix.append(prefix[-1] + (hi - lo))

    def integral(t):
        i = bisect_right(ends, t)
        return prefix[i] + (max(0, t - covered[i][0]) if i < len(ends) else 0)

    def visible(span):
        lo, hi = span
        return max(0, (hi - lo) - (integral(hi) - integral(lo)))

    busy = sum(hi - lo for lo, hi in windows)
    exposed = sum(visible(span) for span in windows)
    rule = RULES["exposed"]
    hidden = max(0, 1 - exposed / busy)
    duration = step.end - step.start
    if (
        duration <= 0
        or exposed < max(rule["floor_us"], rule["min_step_share"] * duration)
        or hidden > rule["max_hidden"] + 1e-9
    ):
        return None
    example = max(matched, key=lambda k: visible(clipped(k)))
    return (
        example,
        exposed,
        dict(
            comm_us=round(busy, 3),
            step_us=round(duration, 3),
            hidden_fraction=round(hidden, 5),
            step_fraction=round(exposed / duration, 5),
        ),
    )


def _outlier(values, rule):
    """Keep a peak example and every member above its leave-one-out baseline."""
    rank = max(values, key=values.get)
    others = [v for r, v in values.items() if r != rank]
    if not others:
        return None
    baseline = median(others)
    gap = values[rank] - baseline
    if baseline <= 0 or gap < max(rule["floor_us"], rule["min_excess"] * baseline):
        return None
    high = []
    for r, value in values.items():
        peer = median(v for other, v in values.items() if other != r)
        if peer > 0 and value - peer >= max(
            rule["floor_us"], rule["min_excess"] * peer
        ):
            high.append(r)
    return (
        rank,
        gap,
        dict(
            flagged_ranks=high,
            observed_us=round(values[rank], 3),
            peer_median_us=round(baseline, 3),
            excess_fraction=round(gap / baseline, 5),
        ),
    )


class StepDiagnostics:
    """One accumulator per phase. Keep just the peak example per signature."""

    def __init__(self):
        self.steps = 0
        self.impact = BarrierImpact()
        self._peaks = {}
        self.counts = Counter()
        self.coverage = Counter()

    def _hit(self, kind, key, metric, source, details, related=None):
        signature = (kind, key)
        row = self._peaks.get(signature)
        # A signature counts at most once per retained step, even with
        # duplicate observations on several ranks.
        if row is None or row["last"] != self.steps:
            self.counts[signature] += 1
        if not row or metric > row["metric_us"]:
            row = dict(
                kind=kind,
                metric_us=metric,
                step=self.steps,
                source=source,
                details=details,
                related=related,
            )
            self._peaks[signature] = row
        row["last"] = self.steps

    def observe(self, group, ranks, engine, records, compute_us, compute_kinds):
        self.steps += 1
        prev = {}
        groups = defaultdict(list)
        matched = defaultdict(list)
        computing = {}
        for rank, step in zip(ranks, group, strict=True):
            r = rank.rank
            groups[tuple(engine.tp_group(r))].append(r)
            computing[r] = []
            streams = {}
            # Step.kernels is already sorted in the trace reader.
            for k in step.kernels:
                if k.kind in compute_kinds and k.duration > 0:
                    computing[r].append(k)
                if k.stream is None:
                    continue
                before = streams.get(k.stream)
                if (
                    k.kind == "comm"
                    and before
                    and before.end <= k.start
                    and before.kind in compute_kinds
                ):
                    prev[id(k)] = before
                streams[k.stream] = k

        self.impact.observe(group, ranks, records, prev, RULES["predecessor"])
        valid_matches = False
        for row in records:
            pairs = row["members"]
            if len(pairs) < 2 or any(k.duration <= 0 for _, k in pairs):
                continue
            valid_matches = True
            for r, k in pairs:
                matched[r].append(k)
            longest, kernel = max(pairs, key=lambda pair: pair[1].duration)
            shortest, fast = min(pairs, key=lambda pair: pair[1].duration)
            gap = kernel.duration - fast.duration
            rule = RULES["wait"]
            if gap < max(rule["floor_us"], rule["min_share"] * kernel.duration):
                continue
            members = tuple(r for r, _ in pairs)
            key = (row["dim"], row["op"], members, row["ordinal"], kernel.nelems)
            info = dict(
                events=[[r, k.event_id, round(k.duration, 3)] for r, k in pairs],
                dim=row["dim"],
                op=row["op"],
                members=list(members),
                ordinal=row["ordinal"],
                nelems=kernel.nelems,
                inferred=any(not k.group for _, k in pairs),
            )
            self._hit(
                "wait",
                key,
                gap,
                _event(longest, kernel),
                dict(
                    **info,
                    shortest_us=round(fast.duration, 3),
                    share=round(gap / kernel.duration, 5),
                ),
                _event(shortest, fast),
            )
            # A wait spread alone does not identify the late rank. Compare
            # immediate same-stream predecessors on all ranks independently.
            pred = {r: prev.get(id(k)) for r, k in pairs}
            if (
                any(p is None for p in pred.values())
                or len({p.name for p in pred.values()}) != 1
            ):
                continue
            self.coverage["comparable_predecessors"] += 1
            outlier = _outlier(
                {r: p.duration for r, p in pred.items()}, RULES["predecessor"]
            )
            if outlier:
                r, diff, metrics = outlier
                comm = dict(pairs)[r]
                self._hit(
                    "predecessor",
                    (key, r, pred[r].name),
                    diff,
                    _event(r, pred[r]),
                    dict(
                        **info,
                        **metrics,
                        predecessors=[
                            [rank, p.event_id, round(p.duration, 3)]
                            for rank, p in pred.items()
                        ],
                        gap_us=round(comm.start - pred[r].end, 3),
                        wait_spread_us=round(gap, 3),
                    ),
                    _event(r, comm),
                )

        self.coverage["steps_with_matches"] += int(valid_matches)
        for members, seen in groups.items():
            if len(seen) < 2 or set(members) != set(seen):
                continue
            self.coverage["tp_group_steps"] += 1
            outlier = _outlier({r: compute_us[r] for r in members}, RULES["compute"])
            if outlier:
                r, gap, metrics = outlier
                if computing[r]:
                    example = max(computing[r], key=lambda k: k.duration)
                    self._hit(
                        "compute",
                        (members, r),
                        gap,
                        _event(r, example),
                        dict(**metrics, members=list(members)),
                    )
        for rank, step in zip(ranks, group, strict=True):
            r = rank.rank
            result = _exposure(step, matched[r], computing[r])
            if result:
                k, value, metrics = result
                members = tuple(engine.tp_group(r))
                self._hit(
                    "exposed",
                    members,
                    value,
                    _event(r, k),
                    dict(**metrics, members=list(members)),
                )

    def summary(self) -> dict[str, Any]:
        rows = []
        for key, peak in self._peaks.items():
            hits = self.counts[key]
            row = {k: v for k, v in peak.items() if k != "last"}
            row.update(
                hits=hits,
                repeated=hits >= 3 and hits * 2 >= self.steps,
                metric_us=round(peak["metric_us"], 3),
            )
            rows.append(row)
        rows.sort(
            key=lambda r: (r["repeated"], r["hits"], r["metric_us"]), reverse=True
        )
        shown = Counter()
        selected = []
        additional = []
        for row in rows:
            if shown[row["kind"]] < PER_KIND:
                selected.append(row)
            elif shown[row["kind"]] < MAX_PER_KIND:
                additional.append(row)
            shown[row["kind"]] += 1
        return dict(
            steps=self.steps,
            rules=RULES,
            impact=self.impact.summary(selected + additional),
            total=len(rows),
            items=selected,
            coverage=dict(self.coverage),
            per_kind_limit=PER_KIND,
            additional=additional,
            max_per_kind=MAX_PER_KIND,
            counts=dict(Counter(row["kind"] for row in rows)),
        )


def impact_brief(scan):
    lines = []
    for x in scan.get("impact", {}).get("items", [])[:3]:
        t = x.get("tuning", {})
        status = t.get("status", "trace_only")
        if t.get("groups"):
            status += f" ({', '.join(t['changed'])}, observed group spread {t['spread_us']} us)"
        lines.append(
            f"TP {x['members']} {x['kernel']}: modeled local barrier shift {x['paired_us']} us/step "
            f"({x['step_pct']}% of GPU step, {x['eligible']}/{x['seen']} comparable, "
            f"{x['supported_steps']}/{x['steps']} steps with both estimates positive), "
            f"{status}. Not a causal estimate or measured savings."
        )
    return lines


def shortlist(summary):
    """Keep an actionable example of each available rule in compact tool results."""
    items = summary.get("items", [])
    first = {}
    for row in items:
        first.setdefault(row["kind"], row)
    front = list(first.values())
    return brief({**summary, "items": front + [r for r in items if r not in front]})[:4]


def brief(summary):
    """Small, deterministic summary for markdown reports and agent tools."""
    lines = []
    for row in summary.get("items", []):
        source = row["source"]
        labels = {
            "wait": "collective duration spread (estimated wait)",
            "compute": "compute above peer median",
            "predecessor": "same-stream predecessor above peer median",
            "exposed": "exposed matched communication",
        }
        lines.append(
            f"{labels[row['kind']]} in {row['hits']}/{summary['steps']} steps, "
            f"peak {row['metric_us']:.2f} us at retained step {row['step']}, "
            f"R{source['rank']} event #{source['event_id']}"
        )
    return lines
