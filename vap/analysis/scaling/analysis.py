"""Compare repeated measurements within one fixed deployment and workload."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from statistics import fmean

from vap.analysis import attribution as attr
from vap.analysis import comm_model

from .inputs import (
    Measurement,
    Source,
    describe,
    read_json,
    read_samples,
    read_timing,
    require,
)


@dataclass(frozen=True)
class Goal:
    ttft_s: float
    tpot_ms: float
    attainment: float

    def __post_init__(self):
        require(
            all(math.isfinite(x) and x >= 0 for x in (self.ttft_s, self.tpot_ms))
            and 0 < self.attainment <= 1,
            "Use nonnegative finite latency limits and an attainment in (0, 1]",
        )


def percentile(samples, fraction):
    seq = sorted(samples)
    i = (len(seq) - 1) * fraction
    lo = int(i)
    return seq[lo] + (seq[math.ceil(i)] - seq[lo]) * (i - lo)


def trace_window(m: Measurement):
    data = read_json(m.source.attribution)
    meta = data["meta"]
    require(
        meta["model"] == m.label["model"]
        and meta["concurrency"] == m.label["concurrency"],
        "Trace workload mismatch",
    )
    top = meta["topology"]
    require(
        top["tp"] == m.tp and all(top.get(k, 1) == 1 for k in ("pp", "dp", "ep")),
        "Trace topology mismatch",
    )
    for key, field in [
        ("--random-input-len", "input_tokens"),
        ("--random-output-len", "output_tokens"),
    ]:
        require(
            int(meta["workload"][key]) == m.label[field], "Trace token length mismatch"
        )
    require(
        not data["quality"].get("causality_violations_over_tolerance"),
        "Trace clock quality failed",
    )
    phase = data["phases"].get("decode")
    require(phase and phase["steps"] >= 2, "No repeated decode steps")
    values = phase["mean"][attr.STEP_KEY]
    require(
        all(math.isfinite(values[k]) and values[k] >= 0 for k in attr.CATEGORIES),
        "Invalid step times",
    )
    metrics = attr.derived_metrics(values)
    active = phase["sequences_per_step"]
    require(
        math.isfinite(active) and active > 0 and metrics["total_us"] > 0,
        "Invalid decode window",
    )
    return dict(
        id=m.source.name,
        steps=phase["steps"],
        active=active,
        step_ms=metrics["total_us"] / 1000,
        exposed_ms=metrics["exposed_comm_us"] / 1000,
        attention_ms=values["attention"] / 1000,
        idle_ms=metrics["idle_us"] / 1000,
        components_us={k: values[k] for k in attr.CATEGORIES},
    )


def describe_run(m, goal, include_latencies=False):
    r = dict(
        id=m.source.name,
        repeat=m.source.repeat,
        role=m.source.role,
        seconds=m.seconds,
        output_tps=m.output_tps,
        pressure=m.pressure,
        samples=m.samples,
        kv_tokens=m.kv,
        warnings=m.warnings,
    )
    if m.pairs:
        if include_latencies:
            r["latency_pairs_s_ms"] = [list(pair) for pair in m.pairs]
        first, token = zip(*m.pairs)
        r.update(
            ttft_p50_s=percentile(first, 0.5),
            ttft_p95_s=percentile(first, 0.95),
            tpot_p95_ms=percentile(token, 0.95),
        )
        if goal:
            hits = sum(f <= goal.ttft_s and p <= goal.tpot_ms for f, p in m.pairs)
            required = math.ceil(Decimal(str(goal.attainment)) * len(m.pairs))
            possible = sorted(f for f, p in m.pairs if p <= goal.tpot_ms)
            r.update(
                required_ttft_s=(
                    possible[required - 1] if len(possible) >= required else None
                ),
                hits=hits,
                attainment=hits / len(m.pairs),
                goodput_per_gpu=hits / m.seconds / m.tp,
            )
    return r


def configuration(
    tp, measurements, traces, expected, goal, rejected, include_latencies=False
):
    runs = [
        describe_run(m, goal, include_latencies)
        for m in sorted(measurements, key=lambda m: m.source.repeat)
    ]
    rates = [r["output_tps"] for r in runs]
    blocks = list(rejected)
    repeats = [r["repeat"] for r in runs]
    if len(set(repeats)) != len(repeats):
        blocks.append("Duplicate repeat")
    if len(set(repeats)) < 2 or set(repeats) != expected:
        blocks.append("Incomplete repeats")
    if any("ttft_p95_s" not in r for r in runs):
        blocks.append("Missing joint latencies")
    rate = fmean(rates)
    row = dict(
        tp=tp,
        runs=runs,
        output_tps=rate,
        per_gpu=rate / tp,
        spread_pct=100 * (max(rates) - min(rates)) / rate,
        pressure=sum(r["pressure"] for r in runs),
        samples=sum(r["samples"] for r in runs),
        decode=traces,
        blocked=blocks,
        passed=None,
        frontier=None,
    )
    if all("ttft_p95_s" in r for r in runs):
        row.update(
            ttft_p95_s=max(r["ttft_p95_s"] for r in runs),
            tpot_p95_ms=max(r["tpot_p95_ms"] for r in runs),
        )
        if goal and not blocks:
            limits = [r["required_ttft_s"] for r in runs]
            row.update(
                required_ttft_s=max(limits) if None not in limits else None,
                passed=all(r["attainment"] >= goal.attainment for r in runs),
                goodput_per_gpu=fmean(r["goodput_per_gpu"] for r in runs),
            )
    return row


def diagnose(left, right):
    factor = left["tp"] / right["tp"]
    speed = right["output_tps"] / left["output_tps"]
    efficiency = speed * factor
    findings = []
    if efficiency > 1 and min(r["output_tps"] for r in right["runs"]) * factor <= max(
        r["output_tps"] for r in left["runs"]
    ):
        findings.append(
            "Repeat ranges overlap the linear baseline. Collect more repeats."
        )
    if efficiency > 1:
        findings.append(
            "Above the linear throughput reference. Check the baseline before attributing the gain to execution."
        )
    if (
        left["pressure"]
        and all(r["samples"] for r in right["runs"])
        and not right["pressure"]
    ):
        findings.append(
            f"Waiting with high KV use falls from {left['pressure']}/{left['samples']} to 0/{right['samples']} samples. Retest at equal logical KV capacity and check active batches."
        )
    elif left["pressure"] and right["pressure"]:
        findings.append(
            "Both layouts show high KV use with waiting. Repeat at lower concurrency."
        )
    result = dict(
        base_tp=left["tp"],
        target_tp=right["tp"],
        speedup=speed,
        efficiency=efficiency,
        above_linear_tps=right["output_tps"] - left["output_tps"] / factor,
        findings=findings,
    )
    if len(left["decode"]) == len(right["decode"]) == 1:
        a, b = left["decode"][0], right["decode"][0]
        if not math.isclose(a["active"], b["active"]):
            findings.append(
                f"Unequal active sequences ({a['active']:g} vs {b['active']:g}). Match batch and context before comparing kernels."
            )
        else:
            scale, _ = comm_model.ratio("all_reduce", left["tp"], right["tp"])
            ideal = attr.ideal_values(a["components_us"], factor, scale)
            result["decode_reference_ms"] = sum(ideal.values()) / 1000
            result["decode_delta_ms"] = {
                k: (b["components_us"][k] - ideal[k]) / 1000 for k in attr.CATEGORIES
            }
            delta = result["decode_delta_ms"]
            largest = max(delta, key=delta.get)
            if delta[largest] > 0:
                findings.append(
                    f"Largest positive decode deviation: {largest} (+{delta[largest]:.2f} ms/step). Verify context length and kernel path before attributing it."
                )
            findings.append(
                "Decode reference scales compute with the GPUs and transfers with the ring's data volume; waiting and idle are fixed. Step deviations do not measure recoverable serving gains."
            )
    else:
        findings.append(
            "Need one matched steady decode window per layout for phase comparison."
        )
    return result


def summarize(items, windows, goal, invalid, include_latencies=False):
    expected = {m.source.repeat for m in items}
    by_tp = defaultdict(list)
    for m in items:
        by_tp[m.tp].append(m)
    rows = [
        configuration(
            tp, by_tp[tp], windows[tp], expected, goal, invalid[tp], include_latencies
        )
        for tp in sorted(by_tp)
    ]
    eligible = [r for r in rows if not r["blocked"]]
    for r in eligible:
        r["efficiency"] = r["per_gpu"] / eligible[0]["per_gpu"]
        r["frontier"] = not any(
            s["per_gpu"] >= r["per_gpu"]
            and s["ttft_p95_s"] <= r["ttft_p95_s"]
            and (s["per_gpu"] > r["per_gpu"] or s["ttft_p95_s"] < r["ttft_p95_s"])
            for s in eligible
        )
    comparisons = [diagnose(a, b) for a, b in zip(eligible, eligible[1:])]
    best = next((r["tp"] for r in eligible if r["passed"]), None)
    status = (
        "insufficient_data"
        if not eligible
        else "descriptive" if not goal else "met" if best else "unmet"
    )
    return dict(
        workload=items[0].label,
        configurations=rows,
        comparisons=comparisons,
        min_tp=best,
        status=status,
    )


def issue_text(exc):
    if isinstance(exc, OSError):
        return f"Input file unavailable ({type(exc).__name__})"
    return str(exc)


def analyze(entries: list[Source], goal: Goal | None, *, include_latencies=False):
    groups = defaultdict(list)
    windows = defaultdict(lambda: defaultdict(list))
    invalid = defaultdict(lambda: defaultdict(list))
    issues = []
    identities = Counter()
    for entry in entries:
        try:
            m = describe(entry)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            issues.append(
                dict(id=entry.name, reason=f"Invalid config: {issue_text(exc)}")
            )
            continue
        if entry.role == "timed":
            try:
                read_timing(m)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                OverflowError,
            ) as exc:
                invalid[m.signature][m.tp].append(f"Rejected {entry.name}")
                issues.append(dict(id=entry.name, reason=issue_text(exc)))
                continue
            try:
                read_samples(m)
            except (OSError, ValueError, TypeError):
                m.kv = None
                m.pressure = m.samples = 0
                m.warnings.append("Server samples could not be aligned")
            groups[m.signature].append(m)
            identities[m.identity] += 1
        if entry.attribution:
            try:
                windows[m.signature][m.tp].append(trace_window(m))
            except (
                OSError,
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                OverflowError,
            ) as exc:
                issues.append(
                    dict(id=entry.name, reason=f"Trace omitted: {issue_text(exc)}")
                )
    results = []
    for key, items in groups.items():
        for m in items:
            if identities[m.identity] > 1:
                invalid[key][m.tp].append(f"Duplicate measurement {m.source.name}")
        results.append(
            summarize(items, windows[key], goal, invalid[key], include_latencies)
        )
    for key, traces in windows.items():
        for tp, records in traces.items():
            if not any(m.tp == tp for m in groups.get(key, [])):
                issues.extend(
                    dict(id=r["id"], reason="No matching timing group") for r in records
                )
    return dict(
        schema_version=1,
        goal=vars(goal) if goal else None,
        groups=results,
        issues=issues,
        timed_runs=sum(map(len, groups.values())),
        requests=sum(m.label["requests"] for ms in groups.values() for m in ms),
    )
