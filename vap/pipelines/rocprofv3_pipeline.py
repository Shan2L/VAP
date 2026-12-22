"""Offline, single-rank HIP graph evidence. Never start or attach to a service."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from vap.pipelines.pipeline import Pipeline
from vap.postprocess.json_trace import iter_trace_events


def _name(raw):
    # Decoration differs between the HIP and ROCprofiler front ends.
    return raw.removesuffix(".kd").removesuffix(" [clone .kd]")


@dataclass(frozen=True)
class Event:
    id: int
    name: str
    start: int | float
    duration_us: float
    corr: str
    queue: str
    device: str


def _torch(path):
    meta = {}
    graphs = set()
    kernels = []
    for idx, e in enumerate(iter_trace_events(path, meta)):
        if e.get("ph") != "X":
            continue
        args = e.get("args") or {}
        corr = args.get("correlation")
        if corr is None:
            continue
        name = e.get("name", "")
        if name.startswith(("hipGraphLaunch", "cudaGraphLaunch")) and e.get("cat") in (
            "hip_runtime",
            "cuda_runtime",
        ):
            graphs.add(str(corr))
        if e.get("cat") != "kernel":
            continue
        stream = args.get("stream")
        if stream is None:
            continue
        kernels.append(
            Event(
                idx,
                _name(name),
                e["ts"],
                e["dur"],
                str(corr),
                str(stream),
                str(args.get("device", "")),
            )
        )
    rank = (meta.get("distributedInfo") or {}).get("rank")
    return [e for e in kernels if e.corr in graphs], rank


_ID = (
    "Agent_Id",
    "Queue_Id",
    "Dispatch_Id",
    "Correlation_Id",
    "Kernel_Name",
    "Start_Timestamp",
    "End_Timestamp",
)
_RESOURCE = (
    "LDS_Block_Size",
    "Scratch_Size",
    "VGPR_Count",
    "SGPR_Count",
    "Accum_VGPR_Count",
)


def _records(path, extra=()):
    with path.open(encoding="utf-8-sig", newline="") as fd:
        rows = csv.DictReader(fd)
        required = set(_ID + extra)
        if not required.issubset(rows.fieldnames or []):
            raise ValueError(
                f"Missing rocprofv3 columns: {sorted(required-set(rows.fieldnames or []))}"
            )
        for row in rows:
            if any(not row[k] for k in required) or None in row:
                raise ValueError("Incomplete CSV record")
            if int(row["End_Timestamp"]) <= int(row["Start_Timestamp"]):
                raise ValueError("Non-positive dispatch interval")
            yield row


def _key(row):
    # A dispatch ID can be reused by another process or profiling pass.
    return tuple(row[k] for k in _ID)


def _geometry(row):
    result = {k: int(row[k]) for k in _RESOURCE if row.get(k)}
    for field in ("Grid_Size", "Workgroup_Size"):
        dims = [row.get(field + "_" + axis) for axis in "XYZ"]
        if all(dims):
            result[field] = [int(x) for x in dims]
        elif row.get(field):
            result[field] = [int(row[field])]
        else:
            raise ValueError(f"Missing {field}")
        if min(result[field]) <= 0:
            raise ValueError("Invalid dispatch geometry")
    return result


def _join(rows, counters):
    by_id = {_key(r): r for r in rows}
    observed = defaultdict(dict)
    if counters is None:
        return observed
    pids = set()
    for row in _records(counters, ("Counter_Name", "Counter_Value", "Process_Id")):
        pids.add(row["Process_Id"])
        key = _key(row)
        ref = by_id.get(key)
        if (
            ref is None
            or (ref.get("Process_Id") and ref["Process_Id"] != row["Process_Id"])
            or len(pids) > 1
        ):
            raise ValueError(
                "Counter row is not from this single-process dispatch trace"
            )
        dims = _geometry(ref)
        for k in ("Grid_Size", "Workgroup_Size"):
            if row.get(k) and int(row[k]) != math.prod(dims[k]):
                raise ValueError("Conflicting dispatch geometry")
        name = row["Counter_Name"]
        value = float(row["Counter_Value"])
        if name in observed[key] or not math.isfinite(value):
            raise ValueError("Repeated or invalid counter value")
        observed[key][name] = value
    return observed


def _rocprof(path, counters):
    rows = list(_records(path))
    if (
        len({r.get("Process_Id") for r in rows}) > 1
        or len({r["Agent_Id"] for r in rows}) > 1
    ):
        raise ValueError("Supply one GPU worker CSV per rank")
    events = []
    extra = {}
    counts = _join(rows, counters)
    for row in rows:
        eid = int(row["Dispatch_Id"])
        if eid in extra:
            raise ValueError("Duplicate dispatch ID")
        start = int(row["Start_Timestamp"])
        events.append(
            Event(
                eid,
                _name(row["Kernel_Name"]),
                start,
                (int(row["End_Timestamp"]) - start) / 1000,
                row["Correlation_Id"],
                row["Queue_Id"],
                row["Agent_Id"],
            )
        )
        pmc = counts.get(_key(row), {})
        extra[eid] = dict(
            geometry=_geometry(row),
            counters=pmc,
            counter_quality=(
                "missing"
                if not pmc
                else "all_zero" if not any(pmc.values()) else "observed"
            ),
        )
    return events, extra


def _groups(events):
    result = defaultdict(list)
    for e in events:
        if (
            not e.name
            or not math.isfinite(e.start)
            or not math.isfinite(e.duration_us)
            or e.duration_us < 0
        ):
            raise ValueError("Invalid kernel event")
        result[e.corr, e.queue, e.device].append(e)
    for group in result.values():
        group.sort(key=lambda e: (e.start, e.id))
    return result


def _family(groups, name):
    # Compare complete queue sequences, never a global GPU timestamp order.
    by_launch = defaultdict(list)
    for (corr, _, _), group in groups.items():
        # Standalone eager/warm-up calls have no multi-dispatch queue context.
        if len(group) > 1 and any(e.name == name for e in group):
            by_launch[corr].append(group)
    return sorted(
        by_launch.values(), key=lambda launch: min(g[0].start for g in launch)
    )


def _resolve(source, source_id, other, extra):
    groups = _groups(source)
    selected = [g for g in groups.values() if any(x.id == source_id for x in g)]
    if len(selected) != 1 or len(selected[0]) < 2:
        raise ValueError(
            "Select a kernel within a recorded graph containing multiple kernels on its stream"
        )
    group = selected[0]
    slot = next(i for i, e in enumerate(group) if e.id == source_id)
    target = group[slot]
    signature = tuple(e.name for e in group)

    def candidates(family):
        return [
            [g[slot] for g in launch if tuple(e.name for e in g) == signature]
            for launch in family
        ]

    original = candidates(_family(groups, target.name))
    replay = candidates(_family(_groups(other), target.name))
    index = next(i for i, items in enumerate(original) if target in items)
    report = dict(
        kernel=target.name,
        source_event=source_id,
        source_us=target.duration_us,
        source_launch=index + 1,
        launches=len(original),
        candidate_launches=len(replay),
        queue_kernels=len(group),
        slot=slot + 1,
        occurrence=signature[: slot + 1].count(target.name),
        occurrences=signature.count(target.name),
        matched_launches=sum(len(g) == 1 for g in replay),
        status="unresolved",
        match=None,
    )
    if source is other:
        report["self_check"] = True
    if len(original) != len(replay):
        report["reason"] = "Different launch counts. Check capture windows."
    elif any(len(items) > 1 for items in original + replay):
        report["reason"] = "Multiple indistinguishable queues."
    elif any(not items for items in original + replay):
        report["reason"] = "Queue sequence differs or is incomplete."
    else:
        series = [items[0] for items in replay]
        match = series[index]
        if extra:
            profiles = [extra[e.id] for e in series]
            summary = {}
            for key in sorted({k for p in profiles for k in p["counters"]}):
                vals = [p["counters"][key] for p in profiles if key in p["counters"]]
                summary[key] = dict(
                    samples=len(vals),
                    minimum=min(vals),
                    median=statistics.median(vals),
                    maximum=max(vals),
                    zeros=vals.count(0),
                )
            report["slot_profile"] = dict(
                samples=len(series),
                counter_summary=summary,
                geometry_variants=len(
                    {json.dumps(p["geometry"], sort_keys=True) for p in profiles}
                ),
                missing=sum(p["counter_quality"] == "missing" for p in profiles),
                all_zero=sum(p["counter_quality"] == "all_zero" for p in profiles),
                dispatch_ids=[e.id for e in series],
            )
        report.update(
            status="structural_candidate",
            match=dict(
                id=match.id,
                correlation=match.corr,
                queue=match.queue,
                device=match.device,
                duration_us=match.duration_us,
                **extra.get(match.id, {}),
            ),
            slot_median_us=statistics.median(e.duration_us for e in series),
            note="Same relative launch and full queue sequence. Verify the capture window, input shapes and rank mapping independently.",
        )
    return report


class Rocprofv3Pipeline(Pipeline):
    """Read only files provided to the local CLI. Do not expose paths via HTTP."""

    def __init__(
        self,
        source: Path,
        event_id: int,
        rank: int,
        replay: Path,
        *,
        counters: Path | None = None,
    ):
        self.source = source
        self.event_id = event_id
        self.rank = rank
        self.replay = replay
        self.counters = counters

    def run_pipeline(self):
        if self.rank < 0 or self.event_id < 0:
            raise ValueError("Invalid rank or event")
        if self.replay.samefile(self.source):
            raise ValueError("Use a separate capture for replay")
        source, srank = _torch(self.source)
        if self.replay.suffix == ".csv":
            other, extra = _rocprof(self.replay, self.counters)
            rrank = None
            mode = "rocprofv3"
        else:
            if self.counters:
                raise ValueError(
                    "Counters require a rocprofv3 kernel CSV from the same pass"
                )
            other, rrank = _torch(self.replay)
            extra = {}
            mode = "torch"
        if any(rank is not None and int(rank) != self.rank for rank in (srank, rrank)):
            raise ValueError("Rank differs from trace metadata")
        return dict(
            rank=self.rank,
            rank_source=(
                "metadata"
                if srank is not None and rrank is not None
                else "user_mapping_required"
            ),
            replay_format=mode,
            **_resolve(source, self.event_id, other, extra),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Torch rank trace (.json or .json.gz)",
    )
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument(
        "--event-id", type=int, required=True, help="Zero-based VAP file event ID"
    )
    parser.add_argument(
        "--replay",
        type=Path,
        required=True,
        help="Same-rank Torch trace or rocprofv3 kernel_trace.csv",
    )
    parser.add_argument(
        "--counters", type=Path, help="Same-pass counter_collection.csv"
    )
    try:
        result = Rocprofv3Pipeline(**vars(parser.parse_args())).run_pipeline()
    except (ValueError, KeyError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["match"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
