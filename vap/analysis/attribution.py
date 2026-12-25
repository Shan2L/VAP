"""Per-layer compute vs communication attribution of vLLM torch-profiler
traces for tensor- and pipeline-parallel runs.

Each rank's GPU timeline is cut into engine steps (vLLM ``execute_context_*``
annotations) and, per pipeline stage, into decoder layers (the stage's TP
all-reduce sequence). Every microsecond of a segment is assigned to exactly
one category: compute (gemm, attention, other, memcpy), communication hidden
by compute (overlap), exposed collective communication split into waiting for
peer ranks (comm_wait) and transfer (comm_xfer), exposed pipeline transfer
(pp_xfer), pipeline bubble (a stage waits for another stage) or idle.
Communicators are mapped to parallel dimensions (TP, PP, DP, EP) by the ranks
they span, so other layouts only need their collectives classified.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import functools
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from vap.analysis import comm_model, critical, diagnostics, gap, hardware, run_facts
from vap.analysis.parallel import exchange, work
from vap.config import parallel_sizes
from vap.postprocess.json_trace import iter_trace_events
from vap.postprocess.phases import _STEP_RE, step_phase

SCHEMA_VERSION = 25
# A decode step this many times longer than the phase median (warm-up, a
# profiler flush) is dropped: one such step can double a mean of a dozen.
OUTLIER_STEP_FACTOR = 3.0
# Decode steps with fewer sequences than this share of the fullest one belong
# to the ramp-up or tail of the load and would dilute the mean.
FULL_BATCH_SHARE = 0.5
# The profiled benchmark may run this much slower than the timed one before
# trace-based speed is flagged as distorted by the profiler.
PROFILER_SLOWDOWN_TOLERANCE = 0.05
TIMELINE_BINS = 1200
HIDING = ("gemm", "attention", "moe", "linear", "other")
COMPUTE = (*HIDING, "memcpy")
COMM = ("comm_wait", "comm_xfer", "comm_unmatched")
EXPOSED = (*COMM, "pp_xfer")
CATEGORIES = (*COMPUTE, "overlap", *COMM, "pp_xfer", "bubble", "idle")
STEP_KEY = "__step__"
# Findings on multi-stream communication start at these levels.
CONTENTION_SHARE = 0.05
CONTENTION_INFLATION = 1.5

KERNEL_CLASSES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Inductor names a fused kernel after its neighbours, including GEMMs and MoE.
    ("other", re.compile(r"^triton_(poi|red|per)_fused")),
    (
        "comm",
        re.compile(
            r"nccl|rccl|msccl|cross_device_reduce|quickreduce"
            r"|all_?reduce|all_?gather|reduce_?scatter",
            re.IGNORECASE,
        ),
    ),
    ("memcpy", re.compile(r"memcpy|memset|copybuffer|fillbuffer", re.IGNORECASE)),
    ("moe", re.compile(r"fused_moe|vllm::moe::|topkgating", re.IGNORECASE)),
    (
        "linear",
        re.compile(
            r"gated_delta|gating_delta|causal_conv1d|fused_post_conv|scaled_dot_kkt"
            r"|chunk_fwd_kernel_o|recompute_w_u|merge_16x16_to|mamba",
            re.IGNORECASE,
        ),
    ),
    (
        "attention",
        # vLLM's Triton prefill attention kernel is just called _fwd_kernel.
        re.compile(
            r"attention|attn|fmha|flash|paged|reshape_and_cache|^_fwd_kernel\b",
            re.IGNORECASE,
        ),
    ),
    (
        "gemm",
        re.compile(
            r"cijk_|gemm|gemv|matmul|wvsplitk|llmm|_mm_|bmm|tensile|hipblaslt"
            r"|wmma|mfma",
            re.IGNORECASE,
        ),
    ),
)
GPU_EVENT_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}
LAUNCH_CATEGORIES = {"cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver"}
TRACE_PATTERNS = (
    "*.pt.trace.json.gz",
    "*.pt.trace.json",
    "*.trace.json.gz",
    "*.trace.json",
)
# Kineto writes ts relative to baseTimeNanoseconds; absolute epoch-us ts are ~1e15.
RELATIVE_TS_LIMIT_US = 1e12
DIM_LABELS = {
    "tp": "TP",
    "pp": "PP",
    "dp": "DP",
    "ep": "EP",
    "world": "World",
    "local": "Local",
    "unknown": "Unknown",
}

_RANK_RE = re.compile(r"(?:^|[_.-])rank-?(\d+)(?=[_.-]|$)")


@functools.lru_cache(maxsize=4096)
def classify_kernel(name: str) -> str:
    for label, pattern in KERNEL_CLASSES:
        if pattern.search(name):
            return label
    return "other"


def step_sequences(name: str) -> int:
    """Requests in a step: context plus generation requests."""
    match = _STEP_RE.match(name)
    return int(match.group(1)) + int(match.group(3)) if match else 0


def collective_op(name: str | None) -> str:
    """Normalized c10d collective name: _allgather_base -> all_gather."""
    if not name:
        return "all_reduce"
    text = name.lower().strip("_")
    for op in (
        "all_reduce",
        "all_gather",
        "reduce_scatter",
        "all_to_all",
        "broadcast",
        "send",
        "recv",
    ):
        if op.replace("_", "") in text.replace("_", ""):
            return op
    return text


@dataclass
class Kernel:
    start: float
    end: float
    kind: str
    name: str
    correlation: int | None
    stream: Any = None
    # c10d collectives carry their name and process group; pynccl ones do not.
    collective: str | None = None
    group: tuple[int, ...] | None = None
    nelems: int | None = None
    dim: str = ""
    event_id: int | None = None
    external: int | None = None
    # Set by `exchange.name` for collectives without a name of their own.
    called: str | None = None
    floor: float | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def op(self) -> str:
        return self.called or collective_op(self.collective)


@dataclass
class Step:
    name: str
    start: float
    end: float
    complete: bool
    kernels: list[Kernel] = field(default_factory=list)

    @property
    def phase(self) -> str:
        return step_phase(self.name)

    @property
    def comms(self) -> list[Kernel]:
        return [kernel for kernel in self.kernels if kernel.kind == "comm"]


@dataclass
class RankTrace:
    rank: int
    path: Path
    base_ns: int | None
    kernels: list[Kernel]
    steps: list[Step]
    unanchored_steps: int
    world_size: int | None = None
    compute_stream: Any = None
    file_index: int = 0
    offset_us: float = 0.0
    phase_counts: dict[str, int] = field(default_factory=dict)
    # Input sizes of the operator that launched a kernel, by external id.
    shapes: dict[int, list] = field(default_factory=dict)

    def shift(self, offset_us: float) -> None:
        self.offset_us += offset_us
        for kernel in self.kernels:
            kernel.start += offset_us
            kernel.end += offset_us
        for step in self.steps:
            step.start += offset_us
            step.end += offset_us


@dataclass(frozen=True)
class Topology:
    """Parallel layout of one vLLM engine; ranks are numbered as in vLLM,
    rank = (dp_index * pp + pp_index) * tp + tp_index. ep is the expert
    parallel group size (tp * dp when expert parallelism is enabled)."""

    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: int = 1

    @property
    def gpus(self) -> int:
        return self.tp * self.pp * self.dp

    @property
    def label(self) -> str:
        parts = [
            f"{name}{size}"
            for name, size in (("TP", self.tp), ("PP", self.pp), ("DP", self.dp))
            if size > 1
        ]
        text = "×".join(parts) or "TP1"
        return f"{text} EP{self.ep}" if self.ep > 1 else text

    def coords(self, rank: int) -> tuple[int, int, int]:
        return rank // (self.tp * self.pp), (rank // self.tp) % self.pp, rank % self.tp

    def stage(self, rank: int) -> int:
        return self.coords(rank)[1]

    def tp_group(self, rank: int) -> tuple[int, ...]:
        first = rank - rank % self.tp
        return tuple(range(first, first + self.tp))

    def comm_dim(self, group: tuple[int, ...] | None) -> str:
        """Parallel dimension of a communicator from the ranks it spans;
        collectives without a recorded group are vLLM's TP communicator."""
        if not group:
            return "tp"
        if len(group) == 1:
            return "local"
        coords = [self.coords(rank) for rank in group]
        varies = tuple(len({c[axis] for c in coords}) > 1 for axis in range(3))
        dims = {
            (False, False, True): "tp",
            (False, True, False): "pp",
            (True, False, False): "dp",
        }
        if varies in dims:
            return dims[varies]
        if self.ep > 1 and not varies[1]:
            return "ep"
        return "world"


@dataclass(frozen=True)
class Layout:
    """Collective sequence of one forward pass: pre_comms on the first
    pipeline stage, then comms_per_layer per decoder layer, then any trailing
    (post) collectives."""

    num_layers: int
    comms_per_layer: int = 2
    pre_comms: int = 1


def pp_partition(num_layers: int, pp: int) -> list[int]:
    """Decoder layers per pipeline stage, split as vLLM's get_pp_indices does."""
    counts = [num_layers // pp] * pp
    for index in range(2, num_layers % pp + 2):
        counts[-index] += 1
    return counts


@dataclass(frozen=True)
class StagePlan:
    stage: int
    first_layer: int
    num_layers: int
    pre_comms: int
    comms_per_layer: int
    prefix: str = ""

    @property
    def required_comms(self) -> int:
        return self.pre_comms + self.comms_per_layer * self.num_layers

    @property
    def layer_labels(self) -> list[str]:
        return [f"L{self.first_layer + i}" for i in range(self.num_layers)]

    def labels(self) -> list[str]:
        return [f"{self.prefix}pre", *self.layer_labels, f"{self.prefix}post"]

    def segments(
        self, step: Step, markers: Sequence[Kernel], compute_stream: Any
    ) -> tuple[list[str], list[float]]:
        if self.num_layers <= 0 or len(markers) < self.required_comms:
            return ["unsegmented"], [step.start, step.end]
        if self.pre_comms:
            pre_end = markers[self.pre_comms - 1].end
        else:
            # Later stages receive the previous stage's activations before layer 1.
            first = markers[0].start
            pre_end = max(
                (
                    kernel.end
                    for kernel in step.kernels
                    if kernel.kind == "comm"
                    and kernel.stream == compute_stream
                    and kernel.end <= first
                ),
                default=step.start,
            )
        bounds = [step.start, pre_end]
        for layer in range(self.num_layers):
            bounds.append(
                markers[self.pre_comms + self.comms_per_layer * (layer + 1) - 1].end
            )
        bounds.append(step.end)
        for index in range(1, len(bounds)):
            bounds[index] = max(bounds[index], bounds[index - 1])
        return self.labels(), bounds

    def marker_role(self, index: int) -> str:
        if index < self.pre_comms:
            return "embedding"
        if index >= self.required_comms:
            return "post"
        slot = (index - self.pre_comms) % self.comms_per_layer
        if self.comms_per_layer == 2:
            return ("attention", "mlp")[slot]
        return f"layer{slot}"


def stage_plans(
    layout: Layout, topology: Topology, typical_markers: dict[int, int]
) -> list[StagePlan]:
    counts = pp_partition(layout.num_layers, topology.pp)
    pre = [layout.pre_comms if stage == 0 else 0 for stage in range(topology.pp)]
    # The trace wins over vLLM's default split (VLLM_PP_LAYER_PARTITION).
    derived = []
    for stage in range(topology.pp):
        markers = typical_markers.get(stage)
        if markers is None:
            break
        layers, rest = divmod(markers - pre[stage], layout.comms_per_layer)
        derived.append(layers if rest in (0, 1) and layers > 0 else -1)
    if len(derived) == topology.pp and sum(derived) == layout.num_layers:
        counts = derived
    prefix = "" if topology.pp == 1 else "S{} "
    plans, first = [], 0
    for stage, count in enumerate(counts):
        plans.append(
            StagePlan(
                stage,
                first,
                count,
                pre[stage],
                layout.comms_per_layer,
                prefix.format(stage),
            )
        )
        first += count
    return plans


def is_marker(kernel: Kernel) -> bool:
    """vLLM's TP all-reduces (pynccl / custom all-reduce) cut the layers."""
    return kernel.kind == "comm" and kernel.dim == "tp" and kernel.op == "all_reduce"


def find_trace_files(trace_dir: Path) -> list[Path]:
    found: dict[Path, None] = {}
    for pattern in TRACE_PATTERNS:
        for path in sorted(trace_dir.glob(pattern)):
            if "merged_trace" not in path.name:
                found[path] = None
    return list(found)


def select_trace_files(profile_dir: Path) -> tuple[list[Path], str]:
    """Rank traces of a run: the clock-aligned set when the distributed
    alignment approved one (vllm-profile/aligned/manifest.json), otherwise
    the raw per-rank traces of the master and every worker node."""
    manifest_path = profile_dir / "aligned" / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = None
    if isinstance(manifest, dict):
        timeline = manifest.get("primary_timeline")
        paths = manifest.get(timeline) if timeline in ("aligned", "clc") else None
        if (
            isinstance(paths, dict)
            and paths
            and all(str(rank).isdigit() for rank in paths)
        ):
            # The manifest stores absolute paths; re-anchor them to this folder so a
            # moved run still resolves and no path outside the run is ever read.
            files = [
                manifest_path.parent / Path(str(path)).name
                for _rank, path in sorted(paths.items(), key=lambda item: int(item[0]))
            ]
            if all(path.is_file() for path in files):
                return files, timeline
    files = find_trace_files(profile_dir)
    workers = profile_dir / "workers"
    if workers.is_dir():
        for node in sorted(path for path in workers.iterdir() if path.is_dir()):
            files += find_trace_files(node)
    return files, "raw"


def _parse_ranks(value: Any) -> tuple[int, ...] | None:
    if isinstance(value, list):
        ranks = [item for item in value if isinstance(item, int)]
    elif isinstance(value, str):
        ranks = [int(item) for item in re.findall(r"\d+", value)]
    else:
        return None
    return tuple(ranks) or None


def read_rank_trace(path: Path, fallback_rank: int) -> RankTrace:
    data = {}

    kernels: list[Kernel] = []
    spans: list[tuple[float, float, str, Any]] = []
    launches: list[tuple[float, Any, int]] = []
    shapes: dict[int, list] = {}
    for event_id, event in enumerate(iter_trace_events(path, data)):
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        ts, dur = event.get("ts"), event.get("dur")
        if not isinstance(ts, (int, float)) or not isinstance(dur, (int, float)):
            continue
        category = event.get("cat")
        name = str(event.get("name", ""))
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        correlation = args.get("correlation")
        correlation = correlation if isinstance(correlation, int) else None
        start, end = float(ts), float(ts) + float(dur)
        if category in GPU_EVENT_CATEGORIES:
            kind = classify_kernel(name) if category == "kernel" else "memcpy"
            collective = args.get("Collective name")
            nelems = args.get("In msg nelems")
            kernels.append(
                Kernel(
                    start,
                    end,
                    kind,
                    name,
                    correlation,
                    args.get("stream", event.get("tid")),
                    collective if isinstance(collective, str) and collective else None,
                    _parse_ranks(args.get("Process Group Ranks")),
                    nelems if isinstance(nelems, int) else None,
                    event_id=event_id,
                    external=args.get("External id"),
                )
            )
        elif category == "cpu_op":
            # The first rank stands for all: their layers have the same sizes.
            if fallback_rank == 0 and args.get("Input Dims"):
                shapes[args.get("External id")] = args["Input Dims"]
        elif category == "user_annotation" and _STEP_RE.match(name):
            spans.append((start, end, name, event.get("tid")))
        elif category in LAUNCH_CATEGORIES and correlation is not None:
            launches.append((start, event.get("tid"), correlation))

    match = _RANK_RE.search(path.name)
    distributed = data.get("distributedInfo")
    distributed = distributed if isinstance(distributed, dict) else {}
    rank = int(match.group(1)) if match else distributed.get("rank")
    if not isinstance(rank, int):
        rank = fallback_rank
    kernels.sort(key=lambda kernel: kernel.start)
    steps, unanchored = _build_steps(kernels, spans, launches)
    base_ns = data.get("baseTimeNanoseconds")
    world = distributed.get("world_size")
    return RankTrace(
        rank,
        path,
        base_ns if isinstance(base_ns, int) else None,
        kernels,
        steps,
        unanchored,
        world if isinstance(world, int) else None,
        file_index=fallback_rank,
        phase_counts=dict(Counter(step_phase(span[2]) for span in spans)),
        shapes=shapes,
    )


def _build_steps(
    kernels: Sequence[Kernel],
    spans: list[tuple[float, float, str, Any]],
    launches: Sequence[tuple[float, Any, int]],
) -> tuple[list[Step], int]:
    """A step starts at the first GPU kernel launched inside its annotation and
    ends where the next step starts, so post-forward work (sampling) and the
    inter-step GPU gap belong to the step that precedes them."""
    spans.sort(key=lambda span: span[0])
    starts_by_tid: dict[Any, list[float]] = defaultdict(list)
    index_by_tid: dict[Any, list[int]] = defaultdict(list)
    for index, (start, _end, _name, tid) in enumerate(spans):
        starts_by_tid[tid].append(start)
        index_by_tid[tid].append(index)

    span_of_correlation: dict[int, int] = {}
    for ts, tid, correlation in launches:
        starts = starts_by_tid.get(tid)
        if not starts:
            continue
        position = bisect.bisect_right(starts, ts) - 1
        if position >= 0:
            index = index_by_tid[tid][position]
            if ts <= spans[index][1]:
                span_of_correlation[correlation] = index

    anchors: dict[int, float] = {}
    for kernel in kernels:
        if kernel.correlation is None:
            continue
        index = span_of_correlation.get(kernel.correlation)
        if index is not None and kernel.start < anchors.get(index, float("inf")):
            anchors[index] = kernel.start

    ordered = sorted((anchor, index) for index, anchor in anchors.items())
    anchor_times = [anchor for anchor, _index in ordered]
    steps = [
        Step(
            spans[index][2],
            anchor,
            anchor_times[position + 1] if position + 1 < len(ordered) else anchor,
            position + 1 < len(ordered),
        )
        for position, (anchor, index) in enumerate(ordered)
    ]
    for kernel in kernels:
        position = bisect.bisect_right(anchor_times, kernel.start) - 1
        if position >= 0:
            steps[position].kernels.append(kernel)
    if steps and steps[-1].kernels:
        steps[-1].end = max(kernel.end for kernel in steps[-1].kernels)
    return steps, len(spans) - len(ordered)


def align_clocks(ranks: Sequence[RankTrace]) -> dict[str, Any]:
    first_ts = [rank.kernels[0].start for rank in ranks if rank.kernels]
    relative = bool(first_ts) and max(first_ts) < RELATIVE_TS_LIMIT_US
    bases = [rank.base_ns for rank in ranks]
    if relative and all(base is not None for base in bases):
        reference = min(base for base in bases if base is not None)
        offsets = {
            rank.rank: ((rank.base_ns or 0) - reference) / 1000.0 for rank in ranks
        }
        method = "baseTimeNanoseconds"
    else:
        offsets = {rank.rank: 0.0 for rank in ranks}
        method = "unaligned_relative_ts" if relative else "absolute_ts"
    for rank in ranks:
        if offsets[rank.rank]:
            rank.shift(offsets[rank.rank])
    return {
        "method": method,
        "offsets_us": {str(rank): offset for rank, offset in offsets.items()},
    }


def match_steps(
    ranks: Sequence[RankTrace], max_shift: int = 8
) -> tuple[list[list[Step]], dict[int, int]]:
    """Pair the same engine step across ranks (same annotation, nearest start)."""
    reference = ranks[0].steps
    shifts: dict[int, int] = {}
    for rank in ranks:
        best: tuple[float, int] | None = None
        for shift in range(-max_shift, max_shift + 1):
            diffs = [
                abs(step.start - rank.steps[index + shift].start)
                for index, step in enumerate(reference)
                if 0 <= index + shift < len(rank.steps)
                and rank.steps[index + shift].name == step.name
            ]
            if len(diffs) < max(1, len(reference) // 2):
                continue
            cost = statistics.median(diffs)
            if best is None or (cost, abs(shift)) < (best[0], abs(best[1])):
                best = (cost, shift)
        shifts[rank.rank] = best[1] if best else 0

    groups: list[list[Step]] = []
    for index, step in enumerate(reference):
        group: list[Step] = []
        for rank in ranks:
            other = index + shifts[rank.rank]
            if not 0 <= other < len(rank.steps) or rank.steps[other].name != step.name:
                break
            group.append(rank.steps[other])
        else:
            groups.append(group)
    return groups, shifts


PPKey = tuple[str, tuple[int, ...] | None, int | None]


def pp_key(kernel: Kernel) -> PPKey:
    op = kernel.op
    return ("p2p" if op in ("send", "recv") else op), kernel.group, kernel.nelems


def match_collectives(
    group: Sequence[Step],
    ranks: Sequence[RankTrace],
    topology: Topology,
    *,
    capture_members: bool = False,
) -> tuple[dict[int, float], list[dict[str, Any]], dict[int, list[float]]]:
    """Within each communicator the k-th collective of a step is the same
    collective on every member rank. The fastest member's kernel time is the
    transfer; the extra kernel time of any other member is spent waiting for
    its peers. Durations need no cross-rank clock alignment. Returns the wait
    of every matched kernel (by id), one record per collective and every
    rank's end-time offset from the communicator's first rank."""
    queues: dict[tuple[str, tuple[int, ...]], dict[int, list[Kernel]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rank, step in zip(ranks, group):
        for kernel in step.comms:
            if kernel.dim in ("pp", "local", exchange.UNKNOWN):
                continue
            if kernel.floor is not None:
                continue  # Its peers are in other replicas.
            members = kernel.group or topology.tp_group(rank.rank)
            queues[(kernel.dim, tuple(members))][rank.rank].append(kernel)
    present = {rank.rank for rank in ranks}
    waits: dict[int, float] = {
        id(kernel): kernel.duration - kernel.floor
        for step in group
        for kernel in step.comms
        if kernel.floor is not None
    }
    records: list[dict[str, Any]] = []
    end_offsets: dict[int, list[float]] = defaultdict(list)
    for (dim, members), by_rank in queues.items():
        lists = [by_rank.get(member, []) for member in members if member in present]
        if (
            len(lists) < 2
            or len(lists) != len(members)
            or len({len(items) for items in lists}) != 1
        ):
            continue
        for index in range(len(lists[0])):
            kernels = [items[index] for items in lists]
            if len({kernel.op for kernel in kernels}) != 1:
                continue
            if (
                kernels[0].op
                in ("all_reduce", "broadcast", "all_gather", "reduce_scatter")
                and len({kernel.nelems for kernel in kernels}) != 1
            ):
                continue
            durations = [kernel.duration for kernel in kernels]
            fastest = min(durations)
            for kernel in kernels:
                waits[id(kernel)] = kernel.duration - fastest
            first_end = kernels[0].end
            for member, kernel in zip(
                [m for m in members if m in present], kernels, strict=True
            ):
                end_offsets[member].append(kernel.end - first_end)
            records.append(
                {
                    "dim": dim,
                    "op": kernels[0].op,
                    "kernel": kernels[0],
                    **(
                        {
                            "members": list(zip(members, kernels, strict=True)),
                            "ordinal": index + 1,
                        }
                        if capture_members
                        else {}
                    ),
                    "xfer_us": fastest,
                    "wait_us_mean": statistics.fmean(durations) - fastest,
                    "wait_us_max": max(durations) - fastest,
                    # No rank can finish a collective before every rank has started it.
                    "violation_us": max(
                        0.0,
                        max(k.start for k in kernels) - min(k.end for k in kernels),
                    ),
                }
            )
    return waits, records, end_offsets


def spilled_pp(steps: Sequence[Step]) -> dict[int, list[Kernel]]:
    """Pipeline kernels still running when a later step starts, by id(step)."""
    carried: dict[int, list[Kernel]] = {}
    pending: list[Kernel] = []
    for step in steps:
        pending = [kernel for kernel in pending if kernel.end > step.start]
        carried[id(step)] = pending
        pending = pending + [k for k in step.comms if k.dim == "pp"]
    return carried


def step_intervals(
    step: Step,
    waits: dict[int, float],
    pp_floor: dict[PPKey, float],
    carried: Sequence[Kernel] = (),
) -> list[tuple[float, float, str]]:
    intervals: list[tuple[float, float, str]] = []
    computing = [kernel for kernel in step.kernels if kernel.kind in HIDING]
    span = (
        (min(k.start for k in computing), max(k.end for k in computing))
        if computing
        else (step.end, step.end)
    )
    # A pipeline kernel launched in an earlier step keeps spinning into this one.
    for kernel in carried:
        xfer = min(kernel.duration, pp_floor.get(pp_key(kernel), kernel.duration))
        low, high = max(kernel.start, step.start), min(kernel.end, step.end)
        split = kernel.end - xfer
        for start, end, kind in (
            (low, min(high, split), "pp_wait"),
            (max(low, split), high, "pp_xfer"),
        ):
            if end > start:
                intervals.append((start, end, kind))
    for kernel in step.kernels:
        if kernel.kind != "comm":
            intervals.append((kernel.start, kernel.end, kernel.kind))
            continue
        if kernel.dim == "pp":
            # A receive spins until the peer stage sends; the fastest instance
            # of the same transfer is the transfer itself. Gaps inside the
            # stage's own forward pass are launch gaps, not a bubble.
            xfer = min(kernel.duration, pp_floor.get(pp_key(kernel), kernel.duration))
            split = kernel.end - xfer
            for low, high in (
                (kernel.start, min(split, span[0])),
                (max(kernel.start, span[1]), split),
            ):
                if high > low:
                    intervals.append((low, high, "pp_wait"))
            intervals.append((split, kernel.end, "pp_xfer"))
            continue
        if kernel.dim == "local":
            intervals.append((kernel.start, kernel.end, "comm_xfer"))
            continue
        wait = waits.get(id(kernel))
        if wait is None:
            intervals.append((kernel.start, kernel.end, "comm_unmatched"))
            continue
        # An early rank spins at the start of the kernel until its peers arrive.
        split = kernel.start + wait
        if wait > 0:
            intervals.append((kernel.start, split, "comm_wait"))
        if kernel.end > split:
            intervals.append((split, kernel.end, "comm_xfer"))
    return intervals


def attribute_interval(
    intervals: Sequence[tuple[float, float, str]], low: float, high: float
) -> dict[str, float]:
    """Sweep [low, high) and assign each instant to exactly one category."""
    events: list[tuple[float, int, str]] = []
    for start, end, kind in intervals:
        start, end = max(start, low), min(end, high)
        if end > start:
            events.append((start, 1, kind))
            events.append((end, -1, kind))
    events.sort(key=lambda event: (event[0], event[1]))
    totals = dict.fromkeys(CATEGORIES, 0.0)
    active: Counter[str] = Counter()
    cursor = low
    for time, delta, kind in events:
        if time > cursor:
            _accumulate(totals, active, time - cursor)
            cursor = time
        active[kind] += delta
    if high > cursor:
        _accumulate(totals, active, high - cursor)
    return totals


def _accumulate(totals: dict[str, float], active: Counter[str], span: float) -> None:
    comm = [kind for kind in COMM if active[kind] > 0]
    hiding = [kind for kind in HIDING if active[kind] > 0]
    if hiding:
        # A stage waiting for its peer while it computes costs nothing.
        if comm or active["pp_xfer"] > 0:
            totals["overlap"] += span
        else:
            for kind in hiding:
                totals[kind] += span / len(hiding)
        return
    if comm:
        for kind in comm:
            totals[kind] += span / len(comm)
    elif active["pp_xfer"] > 0:
        totals["pp_xfer"] += span
    elif active["memcpy"] > 0:
        totals["memcpy"] += span
    elif active["pp_wait"] > 0:
        totals["bubble"] += span
    else:
        totals["idle"] += span


def _timeline_class(active: Counter[str]) -> str:
    """The category _accumulate gives an instant, as one display class."""
    if any(active[kind] > 0 for kind in HIDING):
        if any(active[kind] > 0 for kind in (*COMM, "pp_xfer")):
            return "overlap"
        return "compute"
    if active["comm_xfer"] > 0 or active["comm_unmatched"] > 0:
        return "comm_xfer"
    if active["comm_wait"] > 0:
        return "comm_wait"
    if active["pp_xfer"] > 0:
        return "pp_xfer"
    if active["memcpy"] > 0:
        return "compute"
    if active["pp_wait"] > 0:
        return "bubble"
    return "idle"


def timeline_spans(
    intervals: Sequence[tuple[float, float, str]],
    low: float,
    high: float,
    bins: int = TIMELINE_BINS,
) -> list[list[Any]]:
    """[start, end, class] runs over [low, high), in µs from low; each of
    `bins` equal slices takes the class that fills most of it."""
    events: list[tuple[float, int, str]] = []
    for start, end, kind in intervals:
        start, end = max(start, low), min(end, high)
        if end > start:
            events.append((start, 1, kind))
            events.append((end, -1, kind))
    events.sort(key=lambda event: (event[0], event[1]))
    width = (high - low) / bins if high > low else 0.0
    if not width:
        return []
    filled: list[Counter[str]] = [Counter() for _ in range(bins)]

    def paint(start: float, end: float, kind: str) -> None:
        first = min(bins - 1, int((start - low) / width))
        last = min(bins - 1, int((end - low) / width))
        for index in range(first, last + 1):
            left = max(start, low + index * width)
            right = min(end, low + (index + 1) * width)
            if right > left:
                filled[index][kind] += right - left

    active: Counter[str] = Counter()
    cursor = low
    for time, delta, kind in events:
        if time > cursor:
            paint(cursor, time, _timeline_class(active))
            cursor = time
        active[kind] += delta
    if high > cursor:
        paint(cursor, high, _timeline_class(active))
    runs: list[list[Any]] = []
    for index, counts in enumerate(filled):
        kind = counts.most_common(1)[0][0] if counts else "idle"
        if runs and runs[-1][2] == kind:
            runs[-1][1] = (index + 1) * width
        else:
            runs.append([index * width, (index + 1) * width, kind])
    return [[round(start, 1), round(end, 1), kind] for start, end, kind in runs]


def _peer_evidence(
    records: list[dict[str, Any]], group: Sequence[Step], low: float
) -> list[dict[str, Any]]:
    """Keep an observed, bounded set of events, separate from the display bins.

    The previous completed same-stream kernel is context, not a dependency.
    Duration excess is independent of inter-device clock synchronization.
    """
    previous = {}
    for step in group:
        streams = {}
        for kernel in sorted(step.kernels, key=lambda k: k.start):
            if kernel.stream is None:
                continue
            prior = streams.get(kernel.stream)
            if prior and prior.end <= kernel.start:
                previous[id(kernel)] = prior
            streams[kernel.stream] = kernel
    rows = []
    for record in sorted(records, key=lambda r: -r["wait_us_max"])[:32]:
        members = []
        for rank, kernel in record["members"]:
            prev = previous.get(id(kernel))
            members.append(
                {
                    "rank": rank,
                    "stream": kernel.stream,
                    "correlation": kernel.correlation,
                    "event_id": kernel.event_id,
                    "start_us": round(kernel.start - low, 3),
                    "duration_us": round(kernel.duration, 3),
                    "excess_us": round(kernel.duration - record["xfer_us"], 3),
                    "kernel": _kernel_name(kernel.name, 256),
                    "previous": _kernel_name(prev.name, 256) if prev else None,
                    "gap_us": round(kernel.start - prev.end, 3) if prev else None,
                }
            )
        rows.append(
            {
                "dim": record["dim"],
                "op": record["op"],
                "ordinal": record["ordinal"],
                "max_excess_us": round(record["wait_us_max"], 3),
                "match": (
                    "group"
                    if all(k.group for _, k in record["members"])
                    else "inferred"
                ),
                "members": members,
            }
        )
    return rows


def _token_timeline(
    plans,
    groups: Sequence[Sequence[Step]],
    ranks: Sequence[RankTrace],
    engine: Topology,
    pp_floor: dict[PPKey, float],
    spilled: dict[int, dict[int, list[Kernel]]],
) -> dict[str, Any] | None:
    """Show one observed engine step; PP depth does not determine token cadence."""
    if not groups:
        return None

    def span(steps: Sequence[Step]) -> tuple[float, float]:
        return min(step.start for step in steps), max(step.end for step in steps)

    lengths = [high - low for low, high in map(span, groups)]
    middle = statistics.median(lengths)
    chosen = min(range(len(groups)), key=lambda index: abs(lengths[index] - middle))
    group = groups[chosen]
    low, high = span(group)
    waits, matches, _ = match_collectives(group, ranks, engine, capture_members=True)
    roles = {}
    for rank, step in zip(ranks, group, strict=True):
        markers = [k for k in step.kernels if is_marker(k)]
        plan = plans[engine.stage(rank.rank)]
        roles.update({id(k): plan.marker_role(i) for i, k in enumerate(markers)})
    for row in matches:
        row["role"] = roles.get(id(row["kernel"]))
    intervals = {
        rank.rank: step_intervals(step, waits, pp_floor, spilled[rank.rank][id(step)])
        for rank, step in zip(ranks, group)
    }
    return {
        "window_us": round(high - low, 1),
        "steps": 1,
        "median_of": len(groups),
        "sample_index": chosen,
        "matched_total": len(matches),
        "critical": critical.build(group, ranks, matches),
        "peers": _peer_evidence(matches, group, low),
        # Compact links cover all matches, including those outside the top 32.
        "links": [
            {
                "op": row["op"],
                "dim": row["dim"],
                "ordinal": row["ordinal"],
                "inferred": any(not k.group for _, k in row["members"]),
                "events": [
                    [rank, k.event_id, round(k.duration, 3)]
                    for rank, k in row["members"]
                ],
            }
            for row in matches
        ],
        "ranks": [
            {
                "rank": rank.rank,
                "stage": engine.stage(rank.rank),
                "file_index": rank.file_index,
                "origin_us": low - rank.offset_us,
                "spans": timeline_spans(intervals[rank.rank], low, high),
            }
            for rank in ranks
        ],
    }


def derived_metrics(values: dict[str, float]) -> dict[str, float | None]:
    total = sum(values[category] for category in CATEGORIES)
    exposed = sum(values[category] for category in EXPOSED)
    comm_busy = exposed + values["overlap"]
    compute_busy = sum(values[category] for category in COMPUTE) + values["overlap"]

    def share(value: float) -> float | None:
        return value / total if total else None

    return {
        "total_us": total,
        "compute_us": compute_busy,
        "comm_us": comm_busy,
        "overlap_us": values["overlap"],
        "exposed_comm_us": exposed,
        "bubble_us": values["bubble"],
        "idle_us": values["idle"],
        "compute_share": share(compute_busy),
        "comm_share": share(comm_busy),
        "overlap_ratio": values["overlap"] / comm_busy if comm_busy else None,
        "exposed_comm_share": share(exposed),
        "bubble_share": share(values["bubble"]),
        "idle_share": share(values["idle"]),
        "wait_fraction_of_exposed": values["comm_wait"] / exposed if exposed else None,
    }


def _group_wall(group: Sequence[Step]) -> float:
    return statistics.fmean(step.end - step.start for step in group)


def partial_batch_steps(complete: Sequence[Sequence[Step]]) -> dict[int, int]:
    """Decode steps far below the fullest decode batch, by index into
    complete, with their number of sequences."""
    decode = {
        index: step_sequences(group[0].name)
        for index, group in enumerate(complete)
        if group[0].phase == "decode"
    }
    floor = FULL_BATCH_SHARE * max(decode.values(), default=0)
    return {index: count for index, count in decode.items() if count < floor}


def outlier_steps(
    complete: Sequence[Sequence[Step]], skip: Any = ()
) -> dict[int, float]:
    """Decode steps longer than OUTLIER_STEP_FACTOR x the decode median, by
    index into complete, with that median. Prefill steps differ by batch
    size and are kept."""
    decode = [
        (index, _group_wall(group))
        for index, group in enumerate(complete)
        if group[0].phase == "decode" and index not in skip
    ]
    if len(decode) < 3:
        return {}
    median = statistics.median(wall for _, wall in decode)
    return {
        index: median for index, wall in decode if wall > OUTLIER_STEP_FACTOR * median
    }


def _mean(samples: Sequence[dict[str, float]]) -> dict[str, float]:
    return {
        category: statistics.fmean(sample[category] for sample in samples)
        for category in CATEGORIES
    }


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def _collective_summary(
    records: Sequence[dict[str, Any]], rank_steps: int
) -> list[dict[str, Any]]:
    """Per communicator dimension, operation and role; counts are per step
    and rank."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(record["dim"], record["op"], record["role"])].append(record)
    rows = []
    for (dim, op, role), items in grouped.items():
        xfer = [item["xfer_us"] for item in items]
        wait = [item["wait_us_mean"] for item in items]
        wait_max = [item.get("wait_us_max", 0.0) for item in items]
        members = statistics.fmean(item.get("members", 1) for item in items)
        rows.append(
            {
                "dim": dim,
                "op": op,
                "role": role,
                "count_per_step": len(items) * members / rank_steps,
                "duration_us_mean": statistics.fmean(
                    item["duration_us"] for item in items
                ),
                "xfer_us_mean": statistics.fmean(xfer),
                "xfer_us_p50": _percentile(xfer, 0.5),
                "xfer_us_p90": _percentile(xfer, 0.9),
                "wait_us_mean": statistics.fmean(wait),
                "wait_us_max_p50": _percentile(wait_max, 0.5),
                "wait_us_max_p90": _percentile(wait_max, 0.9),
                "violation_us_max": max(
                    item.get("violation_us", 0.0) for item in items
                ),
            }
        )
    rows.sort(key=_collective_order)
    return rows


def _comm_concurrency(
    step: Step,
) -> tuple[float, float, Counter[str], list[tuple[Kernel, bool]]]:
    """One rank-step: time with communication active on two or more streams,
    time with any communication active, that concurrent time per operation
    pair, and every communication kernel flagged by whether it overlapped a
    kernel of another stream. Independent of the exclusive categories."""
    comms = sorted(step.comms, key=lambda kernel: kernel.start)
    overlapped: set[int] = set()
    live: list[Kernel] = []
    for kernel in comms:
        live = [other for other in live if other.end > kernel.start]
        for other in live:
            if other.stream != kernel.stream and (
                min(other.end, kernel.end) - max(other.start, kernel.start) > 0
            ):
                overlapped.add(id(kernel))
                overlapped.add(id(other))
        live.append(kernel)

    events: list[tuple[float, int, Kernel]] = []
    for kernel in comms:
        start, end = max(kernel.start, step.start), min(kernel.end, step.end)
        if end > start:
            events.append((start, 1, kernel))
            events.append((end, -1, kernel))
    events.sort(key=lambda event: (event[0], event[1]))
    active: dict[Any, Counter[str]] = defaultdict(Counter)
    concurrent = busy = 0.0
    pairs: Counter[str] = Counter()
    cursor = step.start
    for time, delta, kernel in events:
        span = time - cursor
        if span > 0:
            running = {
                stream: {op for op, count in ops.items() if count > 0}
                for stream, ops in active.items()
            }
            running = {stream: ops for stream, ops in running.items() if ops}
            if running:
                busy += span
            if len(running) > 1:
                concurrent += span
                pairs[" + ".join(sorted(set().union(*running.values())))] += span
        cursor = max(cursor, time)
        active[kernel.stream][kernel.op] += delta
    return (
        concurrent,
        busy,
        pairs,
        [(kernel, id(kernel) in overlapped) for kernel in comms],
    )


def analyze_stream_contention(groups: Sequence[Sequence[Step]]) -> dict[str, Any]:
    """Communication that runs on two or more streams of one GPU at once, over
    the complete matched steps of one phase (each group is one engine step on
    every rank). Times are per engine step and GPU. Per operation, kernels
    that overlapped another stream's communication are compared with those
    that ran alone; a ratio above 1 indicates a longer median during overlap."""
    rank_steps = concurrent = busy = total = 0.0
    pairs: Counter[str] = Counter()
    samples: dict[str, dict[bool, list[float]]] = defaultdict(
        lambda: {False: [], True: []}
    )
    for group in groups:
        for step in group:
            rank_steps += 1
            total += step.end - step.start
            step_concurrent, step_busy, step_pairs, flagged = _comm_concurrency(step)
            concurrent += step_concurrent
            busy += step_busy
            pairs.update(step_pairs)
            for kernel, overlapped in flagged:
                samples[kernel.op][overlapped].append(kernel.duration)
    if not rank_steps:
        return {}
    step_us = total / rank_steps
    ops = []
    for op, by_overlap in sorted(samples.items()):
        alone, together = by_overlap[False], by_overlap[True]
        alone_median = statistics.median(alone) if alone else None
        together_median = statistics.median(together) if together else None
        ratio = (
            together_median / alone_median
            if alone_median and together_median is not None
            else None
        )
        ops.append(
            {
                "op": op,
                "alone_count": len(alone),
                "concurrent_count": len(together),
                "alone_median_us": alone_median,
                "concurrent_median_us": together_median,
                "inflation_ratio": ratio,
            }
        )
    return {
        "rank_steps": int(rank_steps),
        "step_us": step_us,
        "comm_busy_us": busy / rank_steps,
        "concurrent_comm_us": concurrent / rank_steps,
        "concurrent_comm_share": concurrent / total if total else 0.0,
        "share_of_comm_busy": concurrent / busy if busy else 0.0,
        "pairs": [
            {
                "pair": pair,
                "us_per_step": span / rank_steps,
                "share_of_step": span / total if total else 0.0,
            }
            for pair, span in pairs.most_common()
        ],
        "ops": ops,
    }


ROLE_ORDER = (
    "embedding",
    "pre",
    "attention",
    "mlp",
    "layers",
    "post",
    "stage transfer",
)
OP_ORDER = (
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "all_to_all",
    "send",
    "recv",
    "broadcast",
)


def _collective_order(row: dict[str, Any]) -> tuple[int, int, int, str]:
    dims = ("tp", "ep", "dp", "pp")

    def rank(items: Sequence[str], value: str) -> int:
        return items.index(value) if value in items else len(items)

    return (
        rank(dims, row["dim"]),
        rank(OP_ORDER, row["op"]),
        rank(ROLE_ORDER, row["role"]),
        row["role"],
    )


def _segment_kind(kernel: Kernel, markers: Sequence[Kernel]) -> str:
    if not markers or kernel.start < markers[0].start:
        return "pre"
    if kernel.start > markers[-1].start:
        return "post"
    return "layers"


def _replicas(ranks: Sequence[RankTrace]) -> list[list[RankTrace]]:
    """vLLM data-parallel engines each number their ranks from 0, so the
    i-th trace of a rank id belongs to replica i."""
    by_rank: dict[int, list[RankTrace]] = defaultdict(list)
    for rank in sorted(ranks, key=lambda item: item.path.name):
        by_rank[rank.rank].append(rank)
    count = max(len(items) for items in by_rank.values())
    return [
        [items[index] for _rank, items in sorted(by_rank.items()) if index < len(items)]
        for index in range(count)
    ]


def analyze(
    trace_files: Sequence[Path],
    layout: Layout,
    topology: Topology | None = None,
    violation_tolerance_us: float = 1.0,
    manager: str | None = None,
) -> dict[str, Any]:
    loaded: list[RankTrace] = []
    skipped: list[str] = []
    rank_counts = {}
    for fallback, path in enumerate(trace_files):
        rank = read_rank_trace(Path(path), fallback)
        if rank.steps or rank.phase_counts or rank.kernels:
            key = str(rank.rank)
            if key in rank_counts:
                key = f"{key}@{fallback}"
            rank_counts[key] = rank.phase_counts
        if not rank.kernels or not rank.steps:
            skipped.append(rank.path.name)
            continue
        loaded.append(rank)
    if not loaded:
        raise ValueError(
            "No trace with GPU kernels and vLLM step annotations was found"
        )
    replicas = _replicas(loaded)
    topology = topology or Topology(tp=len(replicas[0]))
    # Each data-parallel engine is its own TP x PP world.
    engine = Topology(topology.tp, topology.pp, 1, topology.ep)
    if (
        topology.dp > 1
        and len(replicas) == 1
        and [rank.rank for rank in replicas[0]] == list(range(topology.gpus))
    ):
        replicas = [
            replicas[0][start : start + engine.gpus]
            for start in range(0, topology.gpus, engine.gpus)
        ]
        expected_ranks = list(range(topology.gpus))
    else:
        expected_ranks = list(range(engine.gpus)) * topology.dp
    ranks = replicas[0]
    observed = [[rank.rank for rank in replica] for replica in replicas]
    if (
        len(replicas) != topology.dp
        or [rank for ids in observed for rank in ids] != expected_ranks
    ):
        raise ValueError(
            f"Incomplete or duplicate rank traces for {topology.label}: expected "
            f"ranks {expected_ranks}, got {observed}"
        )
    world_sizes = {rank.world_size for rank in loaded if rank.world_size is not None}
    if len(world_sizes) > 1 or not world_sizes.issubset({engine.gpus, topology.gpus}):
        raise ValueError(
            f"Rank traces declare world_size {sorted(world_sizes)}, inconsistent with {topology.label}"
        )
    for rank in ranks:
        streams = Counter(
            kernel.stream for kernel in rank.kernels if kernel.kind in HIDING
        )
        rank.compute_stream = streams.most_common(1)[0][0] if streams else None
        for kernel in rank.kernels:
            if kernel.kind == "comm":
                kernel.dim = engine.comm_dim(kernel.group)

    exchanges = exchange.name(
        ranks, topology, pp_partition(layout.num_layers, topology.pp), manager
    )
    alignment = align_clocks(ranks)
    groups, shifts = match_steps(ranks)
    complete = [group for group in groups if all(step.complete for step in group)]
    partial = partial_batch_steps(complete)
    outliers = outlier_steps(complete, partial)
    dropped = partial.keys() | outliers.keys()
    kept = [group for index, group in enumerate(complete) if index not in dropped]
    decode_steps = {
        index: _group_wall(group)
        for index, group in enumerate(complete)
        if group[0].phase == "decode"
    }
    decode_summary = {}
    if decode_steps:
        decode_summary = {
            "count": len(decode_steps),
            "all_mean_us": statistics.fmean(decode_steps.values()),
            "median_us": statistics.median(decode_steps.values()),
            "filtered_mean_us": statistics.fmean(
                value for index, value in decode_steps.items() if index not in dropped
            ),
            "excluded_indices": [
                position
                for position, index in enumerate(decode_steps)
                if index in dropped
            ],
        }

    typical: dict[int, int] = {}
    for stage in range(engine.pp):
        counts = Counter(
            sum(1 for kernel in step.kernels if is_marker(kernel))
            for group in complete
            for rank, step in zip(ranks, group)
            if engine.stage(rank.rank) == stage
        )
        if counts:
            typical[stage] = counts.most_common(1)[0][0]
    plans = stage_plans(layout, engine, typical)

    pp_floor: dict[PPKey, float] = {}
    for group in kept:
        for step in group:
            for kernel in step.comms:
                if kernel.dim == "pp":
                    key = pp_key(kernel)
                    pp_floor[key] = min(pp_floor.get(key, math.inf), kernel.duration)

    spilled = {rank.rank: spilled_pp(rank.steps) for rank in ranks}

    samples: dict[str, dict[str, dict[int, list[dict[str, float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    collectives: dict[str, list[dict[str, Any]]] = defaultdict(list)
    step_names: dict[str, Counter[str]] = defaultdict(Counter)
    sequences: dict[str, list[int]] = defaultdict(list)
    end_offsets: dict[int, list[float]] = defaultdict(list)
    markers_per_step: dict[str, Counter[int]] = defaultdict(Counter)
    phase_kernels: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(
        lambda: defaultdict(lambda: [0.0, 0])
    )
    step_series: dict[str, list[float]] = defaultdict(list)
    counts = Counter(incomplete_steps=len(groups) - len(complete))
    scans = defaultdict(diagnostics.StepDiagnostics)
    for group in kept:
        phase = group[0].phase
        step_names[phase][group[0].name] += 1
        sequences[phase].append(step_sequences(group[0].name))
        waits, records, offsets = match_collectives(
            group, ranks, engine, capture_members=True
        )
        for member, values in offsets.items():
            end_offsets[member].extend(values)
        rank_totals: list[float] = []
        step_markers: list[list[Kernel]] = []
        for rank, step in zip(ranks, group):
            stage = engine.stage(rank.rank)
            plan = plans[stage]
            markers = [kernel for kernel in step.kernels if is_marker(kernel)]
            step_markers.append(markers)
            markers_per_step[f"S{stage}"][len(markers)] += 1
            labels, bounds = plan.segments(step, markers, rank.compute_stream)
            counts[
                (
                    "unsegmented_rank_steps"
                    if labels == ["unsegmented"]
                    else "segmented_rank_steps"
                )
            ] += 1
            if any(
                kernel.dim not in ("pp", "local") and id(kernel) not in waits
                for kernel in step.comms
            ):
                counts["comm_count_mismatch_rank_steps"] += 1
            carried = spilled[rank.rank][id(step)]
            counts["pp_wait_carried_us"] += sum(
                min(kernel.end, step.end) - step.start for kernel in carried
            )
            intervals = step_intervals(step, waits, pp_floor, carried)
            step_total = dict.fromkeys(CATEGORIES, 0.0)
            for label, low, high in zip(labels, bounds, bounds[1:]):
                values = attribute_interval(intervals, low, high)
                samples[phase][label][rank.rank].append(values)
                for category in CATEGORIES:
                    step_total[category] += values[category]
            samples[phase][STEP_KEY][rank.rank].append(step_total)
            rank_totals.append(sum(step_total.values()))
            for kernel in step.kernels:
                stats = phase_kernels[phase][(kernel.kind, kernel.name)]
                stats[0] += kernel.duration
                stats[1] += 1
            for kernel in step.comms:
                if kernel.floor is not None:
                    wait = kernel.duration - kernel.floor
                    collectives[phase].append(
                        {
                            "dim": kernel.dim,
                            "op": kernel.op,
                            "role": "experts",
                            "duration_us": kernel.duration,
                            "xfer_us": kernel.floor,
                            "wait_us_mean": wait,
                            "wait_us_max": wait,
                        }
                    )
                if kernel.dim == "pp":
                    xfer = min(
                        kernel.duration, pp_floor.get(pp_key(kernel), kernel.duration)
                    )
                    collectives[phase].append(
                        {
                            "dim": "pp",
                            "op": kernel.op,
                            "role": "stage transfer",
                            "duration_us": kernel.duration,
                            "xfer_us": xfer,
                            "wait_us_mean": kernel.duration - xfer,
                            "wait_us_max": kernel.duration - xfer,
                        }
                    )
        scans[phase].observe(
            group,
            ranks,
            engine,
            records,
            {
                r.rank: sum(
                    samples[phase][STEP_KEY][r.rank][-1][k]
                    for k in (*HIDING, "overlap")
                )
                for r in ranks
            },
            HIDING,
        )
        position_of = {
            id(kernel): position
            for position, step in enumerate(group)
            for kernel in step.comms
        }
        marker_index = {
            id(kernel): index
            for markers in step_markers
            for index, kernel in enumerate(markers)
        }
        for record in records:
            record.pop("members")
            record.pop("ordinal")
            kernel = record.pop("kernel")
            position = position_of[id(kernel)]
            owner, markers = ranks[position], step_markers[position]
            if id(kernel) in marker_index:
                role = plans[engine.stage(owner.rank)].marker_role(
                    marker_index[id(kernel)]
                )
            else:
                role = _segment_kind(kernel, markers)
            members = sum(
                1
                for rank in ranks
                if rank.rank in (kernel.group or engine.tp_group(owner.rank))
            )
            collectives[phase].append(
                {
                    **record,
                    "role": role,
                    "members": members,
                    "duration_us": record["xfer_us"] + record["wait_us_mean"],
                }
            )
        step_series[phase].append(statistics.fmean(rank_totals))

    per_token = _time_per_token(complete, ranks, engine, pp_floor, spilled)
    by_phase: dict[str, list[Sequence[Step]]] = defaultdict(list)
    for group in kept:
        by_phase[group[0].phase].append(group)
    stage_of = {rank.rank: engine.stage(rank.rank) for rank in ranks}
    order = [label for plan in plans for label in plan.labels()]
    phases: dict[str, Any] = {}
    for phase, by_label in samples.items():
        labels = [label for label in [*order, "unsegmented"] if label in by_label]
        per_rank = {
            label: {
                str(rank): _mean(values)
                for rank, values in sorted(by_label[label].items())
            }
            for label in [*labels, STEP_KEY]
        }
        mean = {
            label: _mean(list(values.values())) for label, values in per_rank.items()
        }
        stages = []
        for plan in plans:
            members = [rank for rank in ranks if stage_of[rank.rank] == plan.stage]
            step_values = _mean(
                [per_rank[STEP_KEY][str(rank.rank)] for rank in members]
            )
            stages.append(
                {
                    "stage": plan.stage,
                    "ranks": [rank.rank for rank in members],
                    "layers": [plan.first_layer, plan.first_layer + plan.num_layers],
                    "segments": [label for label in plan.labels() if label in mean],
                    "step": step_values,
                    "derived": derived_metrics(step_values),
                }
            )
        rank_steps = len(step_series[phase]) * len(ranks)
        phases[phase] = {
            "diagnostics": scans[phase].summary(),
            "steps": len(step_series[phase]),
            "step_names": dict(step_names[phase].most_common()),
            "sequences_per_step": statistics.fmean(sequences[phase]),
            "per_token": per_token if phase == "decode" else None,
            "largest_batch": _largest_batch(
                step_sequences(group[0].name)
                for group in complete
                if group[0].phase == phase
            ),
            # Steps of a small batch are left out above, but they take their turn.
            "sequences_of_all_steps": statistics.fmean(
                step_sequences(group[0].name)
                for group in complete
                if group[0].phase == phase
            ),
            "segments": labels,
            "segment_stage": {
                label: plan.stage for plan in plans for label in plan.labels()
            },
            "mean": mean,
            "per_rank": per_rank,
            "derived": {
                label: derived_metrics(values) for label, values in mean.items()
            },
            "stages": stages,
            "collectives": _collective_summary(collectives[phase], rank_steps),
            "kernels": _phase_kernels(phase_kernels[phase], rank_steps),
            **(
                {"work": work.table(by_phase[phase], ranks[0].steps, ranks[0].shapes)}
                if phase == "decode" and topology.gpus == topology.tp
                else {}
            ),
            "contention": analyze_stream_contention(by_phase[phase]),
            "step_us_series": [round(value, 1) for value in step_series[phase]],
            **(
                {"raw_step_us_series": list(decode_steps.values())}
                if phase == "decode"
                else {}
            ),
            "token_timeline": _token_timeline(
                plans, by_phase[phase], ranks, engine, pp_floor, spilled
            ),
        }

    all_records = [record for records in collectives.values() for record in records]
    violations = [
        record.get("violation_us", 0.0)
        for record in all_records
        if record["dim"] != "pp"
    ]
    kernel_time: dict[str, Counter[str]] = defaultdict(Counter)
    kernel_calls: dict[str, Counter[str]] = defaultdict(Counter)
    comm_streams: set[str] = set()
    compute_streams: set[str] = set()
    separate_comm_stream = False
    for rank in ranks:
        rank_comm: set[str] = set()
        rank_compute: set[str] = set()
        for kernel in rank.kernels:
            kernel_time[kernel.kind][kernel.name] += kernel.duration
            kernel_calls[kernel.kind][kernel.name] += 1
            if kernel.kind == "comm" and kernel.dim not in ("pp", "local"):
                rank_comm.add(str(kernel.stream))
            elif kernel.kind in HIDING:
                rank_compute.add(str(kernel.stream))
        separate_comm_stream |= bool(rank_comm - rank_compute)
        comm_streams |= rank_comm
        compute_streams |= rank_compute
    # Collectives end almost together on all members, so a steady end-time
    # difference is clock offset that the alignment did not remove.
    residual = {
        str(rank): statistics.median(values)
        for rank, values in sorted(end_offsets.items())
        if values
    }
    expected = {f"S{plan.stage}": plan.required_comms for plan in plans}
    return {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "phase_counts": rank_counts,
            # How the expert layers exchange tokens, checked against every step.
            "exchanges": exchanges,
            "world_size": len(ranks),
            "topology": asdict(topology),
            "parallel": topology.label,
            "gpus": topology.gpus,
            "ranks": {
                str(rank.rank): {
                    "file": rank.path.name,
                    "stage": stage_of[rank.rank],
                    "tp_index": engine.coords(rank.rank)[2],
                }
                for rank in ranks
            },
            "replicas": len(replicas),
            "skipped_files": skipped,
            "layout": {
                **asdict(layout),
                "stage_layers": [
                    [plan.first_layer, plan.first_layer + plan.num_layers]
                    for plan in plans
                ],
            },
            "categories": list(CATEGORIES),
            "units": "microseconds per engine step",
        },
        "quality": {
            "alignment": alignment,
            "residual_clock_offset_us": residual,
            "residual_clock_offset_us_max_abs": max(
                (abs(value) for value in residual.values()), default=0.0
            ),
            "streams": {
                "comm": sorted(comm_streams),
                "compute": sorted(compute_streams),
                "comm_on_separate_stream": separate_comm_stream,
            },
            "expected_markers_per_step": expected,
            "markers_per_step": {
                stage: {str(count): steps for count, steps in sorted(counter.items())}
                for stage, counter in sorted(markers_per_step.items())
            },
            "step_shift_vs_rank0": {str(rank): shift for rank, shift in shifts.items()},
            "matched_steps": len(groups),
            "decode_summary": decode_summary,
            "outlier_steps": [
                {
                    "phase": complete[index][0].phase,
                    "wall_us": round(_group_wall(complete[index]), 1),
                    "phase_median_us": round(median, 1),
                }
                for index, median in sorted(outliers.items())
            ],
            "partial_batch_steps": [
                {
                    "sequences": count,
                    "wall_us": round(_group_wall(complete[index]), 1),
                }
                for index, count in sorted(partial.items())
            ],
            "unanchored_steps": {
                str(rank.rank): rank.unanchored_steps for rank in ranks
            },
            **counts,
            "collectives_checked": len(violations),
            "causality_violation_us_max": max(violations, default=0.0),
            "causality_violations_over_tolerance": sum(
                1 for value in violations if value > violation_tolerance_us
            ),
            "violation_tolerance_us": violation_tolerance_us,
        },
        "kernels": {
            kind: [
                {
                    "name": name,
                    "total_us": round(total, 3),
                    "calls": kernel_calls[kind][name],
                }
                for name, total in kernel_time[kind].most_common(15)
            ]
            for kind in ("comm", *COMPUTE)
        },
        "phases": phases,
    }


def _phase_kernels(
    stats: dict[tuple[str, str], list[float]], rank_steps: int
) -> list[dict[str, Any]]:
    """Kernel time and calls per step and rank, largest first."""
    rows = [
        {
            "kind": kind,
            "name": name,
            "us_per_step": total / rank_steps,
            "calls_per_step": calls / rank_steps,
        }
        for (kind, name), (total, calls) in stats.items()
    ]
    return sorted(rows, key=lambda row: -row["us_per_step"])


LABELS = {
    "gemm": "GEMM",
    "attention": "Attention",
    "moe": "MoE experts and routing",
    "linear": "Linear attention",
    "other": "Other compute",
    "memcpy": "Memcpy",
    "overlap": "Comm hidden by compute",
    "comm_wait": "Comm wait (exposed)",
    "comm_xfer": "Comm transfer (exposed)",
    "comm_unmatched": "Comm unmatched (exposed)",
    "pp_xfer": "PP transfer (exposed)",
    "bubble": "Pipeline bubble",
    "idle": "Idle",
}
GROUPS = (
    ("Compute", COMPUTE),
    ("Comm hidden by compute", ("overlap",)),
    ("Exposed collective comm", COMM),
    ("PP transfer", ("pp_xfer",)),
    ("Pipeline bubble", ("bubble",)),
    ("Idle", ("idle",)),
)
METHOD_LINES = (
    "Each rank's GPU timeline is cut into engine steps (vLLM `execute_context_*` "
    "annotations; a step runs from its first kernel to the next step's first kernel) "
    "and, per pipeline stage, into decoder layers by the stage's TP all-reduce "
    "sequence. `pre` ends at the embedding all-reduce (first stage) or after the "
    "received activations are gathered (later stages); `post` is the rest of the step.",
    "Every microsecond is assigned to exactly one category. Comm hidden by compute: "
    "a communication kernel transfers while a compute kernel runs. Exposed comm: "
    "communication runs and no compute does. Pipeline bubble: the only running kernel "
    "is a pipeline receive waiting for another stage. Idle: no kernel runs.",
    "Exposed collective comm is split per collective: transfer is the fastest member "
    "rank's kernel time; wait is the rest of this rank's kernel time (an early rank "
    "spins until its peers arrive). Pipeline sends and receives count their fastest "
    "instance as transfer and the rest as waiting. Neither uses cross-rank clocks.",
    "Communicators are mapped to parallel dimensions by the ranks they span "
    "(TP, PP, DP, EP). Values are per generated token: the time in which every running "
    "sequence decodes one token (pipeline-parallel decode needs one step per "
    "micro-batch; comparable to TPOT), averaged over the GPUs of the run.",
)


def run_header(result: dict[str, Any]) -> dict[str, Any]:
    meta = result["meta"]
    topology = meta.get("topology") or {"tp": meta["world_size"]}
    return {
        "run": meta.get("run_dir") or meta.get("trace_dir"),
        "phase_coverage": meta.get("phase_coverage"),
        "mixed_request_rate": meta.get("mixed_request_rate"),
        "model": meta.get("model"),
        "parallel": meta.get("parallel") or f"TP{meta['world_size']}",
        "topology": topology,
        "gpus": meta.get("gpus") or meta["world_size"],
        "concurrency": meta.get("concurrency"),
        "bench": meta.get("bench") or {},
        "bench_profiled": meta.get("bench_profiled") or {},
        "measurement_id": meta.get("measurement_id"),
        "timing_source": meta.get("timing_source", "unknown"),
        "decode_summary": result.get("quality", {}).get("decode_summary", {}),
        "workload": meta.get("workload") or {},
        "deployment": meta.get("deployment") or {},
        "facts": meta.get("facts") or {},
    }


def comparison_issues(a: dict, b: dict) -> list[str]:
    issues = []
    if a.get("measurement_id") and a.get("measurement_id") == b.get("measurement_id"):
        issues.append("duplicate measurement")
    for key in ("model", "concurrency"):
        if not a.get(key) or not b.get(key) or a[key] != b[key]:
            issues.append(key)
    if a.get("mixed_request_rate") != b.get("mixed_request_rate"):
        issues.append("profile capture request rate")
    left, right = a.get("workload") or {}, b.get("workload") or {}
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right or left[key] != right[key]:
            issues.append(key)
    for label, header in (("A", a), ("B", b)):
        if header.get("timing_source") != "profiler_off":
            issues.append(f"{label} timing source unknown")
        workload = header.get("workload") or {}
        expected = _int_arg(workload, "--num-prompts")
        bench = header["bench"]
        if not workload.get("--dataset-name"):
            issues.append(f"{label} dataset unknown")
        if workload.get("--dataset-name") == "random" and not all(
            _int_arg(workload, key)
            for key in ("--random-input-len", "--random-output-len")
        ):
            issues.append(f"{label} random lengths unknown")
        if not expected or bench.get("failed") or bench.get("requests") != expected:
            issues.append(f"{label} incomplete or unknown request count")
    return issues


def profiler_slowdown(header: dict[str, Any]) -> float | None:
    """How much slower the profiled benchmark ran than the timed one (output
    throughput), e.g. 0.085 for 8.5%; None without both benchmarks."""
    if header.get("timing_source", "profiler_off") != "profiler_off":
        return None
    if header.get("mixed_request_rate") is not None:
        return None
    timed_n = (header.get("bench") or {}).get("requests")
    profiled_n = (header.get("bench_profiled") or {}).get("requests")
    if timed_n and profiled_n and timed_n != profiled_n:
        return None
    timed = (header.get("bench") or {}).get("output_tok_s")
    profiled = (header.get("bench_profiled") or {}).get("output_tok_s")
    if not timed or not profiled:
        return None
    return (timed - profiled) / timed


def _profiler_text(header: dict[str, Any], label: str = "") -> str | None:
    slowdown = profiler_slowdown(header)
    if slowdown is None or abs(slowdown) <= PROFILER_SLOWDOWN_TOLERANCE:
        return None
    timed = header["bench"]["output_tok_s"]
    profiled = header["bench_profiled"]["output_tok_s"]
    return (
        f"{label}the profiled benchmark ran {abs(slowdown):.1%} "
        f"{'slower' if slowdown > 0 else 'faster'} than the timed one "
        f"({profiled:.2f} vs {timed:.2f} output tok/s). Seeds and profiling may both "
        "affect the result. Use timed metrics for speed."
    )


def _time_per_token(
    complete: Sequence[Sequence[Step]],
    ranks: Sequence[RankTrace],
    engine: Topology,
    pp_floor: dict[PPKey, float],
    spilled: dict[int, dict[int, list[Kernel]]],
) -> dict[str, Any] | None:
    """Where all the time between the starts of successive decode steps goes, divided by
    the tokens of these steps. Batches of every size count, and what lies between two steps
    is `between`. Mean over the cards of one replica.

    Right after a prefill some cards wait for others that still compute prompts. Such steps
    take many times the usual and belong to the first tokens, not to decoding."""
    follows = {
        rank.rank: {id(a): b for a, b in zip(rank.steps, rank.steps[1:])}
        for rank in ranks
    }
    parts = {rank.rank: dict.fromkeys((*CATEGORIES, "between"), 0.0) for rank in ranks}
    kernels: dict[tuple[str, str], float] = defaultdict(float)
    tokens = dict.fromkeys(parts, 0)
    found = []
    for group in complete:
        after = [follows[rank.rank].get(id(step)) for rank, step in zip(ranks, group)]
        if group[0].phase == "decode" and all(s and s.phase == "decode" for s in after):
            longest = max(b.start - a.start for a, b in zip(group, after))
            found.append((longest, group, after))
    usual = statistics.median([row[0] for row in found]) if found else 0.0
    found = [row[1:] for row in found if row[0] <= 2.5 * usual]
    for group, after in found:
        waits, _, _ = match_collectives(group, ranks, engine)
        for rank, step, later in zip(ranks, group, after):
            total = parts[rank.rank]
            tokens[rank.rank] += step_sequences(step.name)
            intervals = step_intervals(
                step, waits, pp_floor, spilled[rank.rank][id(step)]
            )
            end = min(step.end, later.start)
            for kind, value in attribute_interval(intervals, step.start, end).items():
                total[kind] += value
            total["between"] += later.start - end
            for kernel, us in work.visible(step):
                kernels[kernel.kind, kernel.name] += us
    if not found or not all(tokens.values()):
        return None
    mean = {
        kind: statistics.fmean(parts[rank][kind] / tokens[rank] for rank in parts)
        for kind in (*CATEGORIES, "between")
    }
    return {
        "steps": len(found),
        "sequences": statistics.fmean(tokens.values()) / len(found),
        "parts_us": mean,
        # Without the time under a longer kernel, to divide the compute among them.
        "kernels": [[kind, name, us] for (kind, name), us in sorted(kernels.items())],
    }


def _largest_batch(sizes: Iterable[int]) -> int:
    """The largest size that is no exception."""
    counts = Counter(sizes)
    usual = [size for size, count in counts.items() if count >= 0.1 * counts.total()]
    return max(usual, default=0)


def steps_per_round(result: dict[str, Any], phase: str) -> float:
    """Engine steps in which every running sequence decodes one token: one
    step per pipeline micro-batch in flight."""
    data = result["phases"][phase]
    topology = result["meta"].get("topology") or {}
    pp, dp = topology.get("pp", 1), topology.get("dp", 1)
    sequences = (
        data.get("sequences_of_all_steps") or data.get("sequences_per_step") or 0
    )
    if phase != "decode" or pp <= 1 or not sequences:
        return 1.0
    concurrency = result["meta"].get("concurrency")
    if not concurrency:
        return float(pp)
    return min(float(pp), max(1.0, concurrency / dp / sequences))


def _scaled(values: dict[str, float], factor: float) -> dict[str, float]:
    return {category: values[category] * factor for category in CATEGORIES}


# More GPUs share the compute. Transfers follow the communication model; waiting,
# pipeline and idle time stay as in A because nothing predicts them yet.
SCALES_WITH_GPUS = frozenset((*COMPUTE, "overlap"))
TRANSFERS = frozenset(("comm_xfer", "comm_unmatched"))


def ideal_values(
    values: dict[str, float], factor: float, comm_scale: float | None = None
) -> dict[str, float]:
    """B's ideal from A's values: compute times gpus_A / gpus_B, transfers times
    comm_scale, the rest as in A."""
    scale = dict.fromkeys(CATEGORIES, 1.0) | dict.fromkeys(SCALES_WITH_GPUS, factor)
    if comm_scale is not None:
        scale |= dict.fromkeys(TRANSFERS, comm_scale)
    return {category: values[category] * scale[category] for category in CATEGORIES}


def _step_tokens(data: dict[str, Any]) -> float | None:
    """Mean number of tokens one engine step of this phase computes."""
    total = steps = 0
    for name, count in (data.get("step_names") or {}).items():
        match = _STEP_RE.match(name)
        if match:
            total += count * (int(match.group(2)) + int(match.group(4)))
            steps += count
    return total / steps if steps else None


def _message_bytes(run: dict[str, Any], phase: str) -> float | None:
    """One hidden state per token: what a TP all-reduce of this phase carries."""
    shape = run["meta"].get("model_shape") or {}
    parts = (
        _step_tokens(run["phases"][phase]),
        shape.get("hidden_size"),
        shape.get("dtype_bytes"),
    )
    return math.prod(parts) if all(parts) else None


def _hardware(run: dict[str, Any], profile: dict[str, Any] | None) -> dict | None:
    """State of the cards of one run, and what slow links cost it per output token."""
    devices = (run["meta"].get("deployment") or {}).get("devices") or []
    if not profile or not devices:
        return None
    data, size = run["phases"].get("decode"), None
    if data and (run["meta"].get("topology") or {}).get("tp") == len(devices):
        size = _message_bytes(run, "decode")
    count = sum(
        row["count_per_step"]
        for row in (data or {}).get("collectives") or []
        if row["dim"] == "tp" and row["op"] == "all_reduce"
    )
    return hardware.of_run(profile, devices, size, count)


def communication_scale(
    base: dict[str, Any],
    target: dict[str, Any],
    phase: str,
    profile: dict[str, Any] | None = None,
) -> tuple[float | None, str | None]:
    """How much longer A's transfers should take at B's TP size, and whether that
    comes from measurements of the machine or only from the ring's data volume."""
    first, second = (
        run["meta"].get("topology") or {"tp": run["meta"]["world_size"]}
        for run in (base, target)
    )
    if any(first.get(k, 1) != second.get(k, 1) for k in ("pp", "dp", "ep")):
        return None, None
    if first["tp"] == second["tp"]:
        return 1.0, None
    if second["tp"] == 1:
        return 0.0, None
    data, size = base["phases"][phase], _message_bytes(base, phase)
    if profile and not hardware.same_links(profile, first["tp"], second["tp"]):
        profile = None
    rows = [row for row in data.get("collectives") or [] if row["dim"] == "tp"]
    rows = rows or [{"op": "all_reduce", "count_per_step": 1, "xfer_us_mean": 1}]
    before = after = 0.0
    bases: dict[str, float] = defaultdict(float)
    for row in rows:
        # Only all-reduces carry one hidden state per token.
        known = size if row["op"] == "all_reduce" else None
        scale, basis = comm_model.ratio(
            row["op"], first["tp"], second["tp"], known, profile
        )
        if scale is None:
            continue
        weight = row["count_per_step"] * row["xfer_us_mean"]
        before += weight
        after += weight * scale
        bases[basis] += weight
    if not before:
        return None, None
    return after / before, max(bases, key=bases.__getitem__)


def _non_layer(data: dict[str, Any]) -> dict[str, float]:
    """Per rank: the step minus the decoder layers of the rank's stage."""
    samples = []
    for rank, step in data["per_rank"][STEP_KEY].items():
        values = dict(step)
        for label in _decoder_layers(data["segments"]):
            layer = data["per_rank"].get(label, {}).get(rank)
            if layer:
                for category in CATEGORIES:
                    values[category] -= layer[category]
        samples.append(values)
    return _mean(samples)


PILLARS = (
    ("compute", (*COMPUTE, "overlap")),
    ("communication", COMM),
    ("pipeline", ("pp_xfer", "bubble")),
    ("idle", ("idle",)),
)
PILLAR_LABELS = {
    "compute": "compute",
    "communication": "communication",
    "pipeline": "pipeline wait",
    "idle": "idle",
}


def _pillars(values: dict[str, float]) -> dict[str, float]:
    """Compute (including time when communication runs under it), exposed
    communication, waiting on another pipeline stage, and idle GPU time."""
    return {name: sum(values[c] for c in members) for name, members in PILLARS}


def _rank_rows(data: dict[str, Any], spr: float) -> list[dict[str, Any]]:
    stage_of = {
        rank: stage["stage"]
        for stage in data.get("stages") or []
        for rank in stage["ranks"]
    }
    return [
        {
            "rank": int(rank),
            "stage": stage_of.get(int(rank), 0),
            "values": _scaled(values, spr),
        }
        for rank, values in sorted(
            data["per_rank"][STEP_KEY].items(), key=lambda item: int(item[0])
        )
    ]


def work_model(result: dict[str, Any], phase: str) -> dict[str, Any]:
    """What one GPU reads per generated token under the parallel layout: its
    share of the decoder weights (decode GEMMs are bound by weight reads) and
    of the KV cache (attention), and the estimated size of one TP all-reduce
    of hidden states."""
    meta, data = result["meta"], result["phases"][phase]
    topology = meta.get("topology") or {"tp": meta["world_size"]}
    tp, pp, dp = (topology.get(key) or 1 for key in ("tp", "pp", "dp"))
    spr = steps_per_round(result, phase)
    shape = meta.get("model_shape") or {}
    num_layers = (meta.get("layout") or {}).get("num_layers")
    stages = [
        {
            "stage": stage["stage"],
            "gpus": len(stage["ranks"]),
            "layers": stage["layers"][1] - stage["layers"][0],
        }
        for stage in data.get("stages") or []
    ]
    gpus = sum(stage["gpus"] for stage in stages)
    layer_fraction = (
        sum(stage["gpus"] * stage["layers"] for stage in stages) / gpus / num_layers
        if gpus and num_layers
        else 1 / pp
    )
    kv_heads = shape.get("kv_heads")
    kv_split = max(1 / tp, 1 / kv_heads) if kv_heads else 1 / tp
    sequences = data.get("sequences_per_step") or 0
    concurrency = meta.get("concurrency")
    sequence_fraction = (
        min(1.0, sequences * spr / concurrency) if concurrency and sequences else 1 / dp
    )
    hidden, width = shape.get("hidden_size"), shape.get("dtype_bytes")
    return {
        "tp": tp,
        "pp": pp,
        "dp": dp,
        "steps_per_token": spr,
        "sequences_per_step": sequences,
        "stages": stages,
        "layers_per_gpu": layer_fraction * num_layers if num_layers else None,
        "weight_share": layer_fraction / tp * spr,
        "kv_share": layer_fraction * kv_split * sequence_fraction,
        "allreduce_bytes": (
            sequences * hidden * width if hidden and width and sequences else None
        ),
    }


def _stage_gpu_share(data: dict[str, Any]) -> dict[int, float]:
    """Fraction of the run's GPUs in each pipeline stage."""
    stages = data.get("stages") or []
    total = sum(len(stage["ranks"]) for stage in stages)
    return (
        {stage["stage"]: len(stage["ranks"]) / total for stage in stages}
        if total
        else {}
    )


def compare(
    base: dict[str, Any],
    target: dict[str, Any],
    profile: dict[str, Any] | None = None,
    machines: tuple[dict | None, dict | None] = (None, None),
) -> dict[str, Any]:
    """Changes from base (A) to target (B) per generated token, averaged over
    the GPUs. With the same GPU count the change is target - base (mode
    "same_gpus"); otherwise it is target - B's ideal (mode "scaling"): A's
    compute times gpus_A / gpus_B, A's transfers times comm_scale (from the
    machine's measured profile if given, else the ring's data volume), and A's
    waiting, pipeline wait and idle. A decoder layer counts with its
    share of the token: its wall time on the GPUs of its pipeline stage
    ("wall_us") times that stage's share of all GPUs, so the layers
    ("layer_sum") and "non_layer" add up to the time per token."""
    head_a, head_b = run_header(base), run_header(target)
    factor = head_a["gpus"] / head_b["gpus"]
    phases: dict[str, Any] = {}
    for phase in sorted(base["phases"].keys() & target["phases"].keys()):
        left, right = base["phases"][phase], target["phases"][phase]
        comm_scale, comm_source = communication_scale(base, target, phase, profile)
        spr_a, spr_b = steps_per_round(base, phase), steps_per_round(target, phase)
        round_a = _scaled(left["mean"][STEP_KEY], spr_a)
        round_b = _scaled(right["mean"][STEP_KEY], spr_b)
        total_a, total_b = sum(round_a.values()), sum(round_b.values())
        speedup = total_a / total_b if total_b else None
        series = [
            [value * spr_a for value in left.get("step_us_series") or []],
            [value * spr_b for value in right.get("step_us_series") or []],
        ]
        noise = (
            math.sqrt(
                sum(statistics.variance(values) / len(values) for values in series)
            )
            if all(len(values) > 1 for values in series)
            else None
        )
        share_a, share_b = _stage_gpu_share(left), _stage_gpu_share(right)
        layers = []
        labels_a, labels_b = _decoder_layers(left["segments"]), _decoder_layers(
            right["segments"]
        )
        for label in sorted(
            set(labels_a) | set(labels_b), key=lambda text: int(text[1:])
        ):
            stage_a = left.get("segment_stage", {}).get(label, 0)
            stage_b = right.get("segment_stage", {}).get(label, 0)
            wall_a = _scaled(left["mean"][label], spr_a) if label in labels_a else None
            wall_b = _scaled(right["mean"][label], spr_b) if label in labels_b else None
            side_a = _scaled(wall_a, share_a.get(stage_a, 1.0)) if wall_a else None
            side_b = _scaled(wall_b, share_b.get(stage_b, 1.0)) if wall_b else None
            layers.append(
                {
                    "label": label,
                    "stage_a": stage_a,
                    "stage_b": stage_b,
                    "a": side_a,
                    "b": side_b,
                    "a_metrics": derived_metrics(side_a) if side_a else None,
                    "b_metrics": derived_metrics(side_b) if side_b else None,
                    "wall_us": {
                        "a": sum(wall_a.values()) if wall_a else None,
                        "b": sum(wall_b.values()) if wall_b else None,
                    },
                    "change_us": (
                        sum(side_b.values())
                        - sum(ideal_values(side_a, factor, comm_scale).values())
                        if side_a and side_b
                        else None
                    ),
                }
            )
        layer_sum = {
            side: {
                category: sum(row[side][category] for row in layers if row[side])
                for category in CATEGORIES
            }
            for side in ("a", "b")
        }
        stages = {
            side: [
                {
                    "stage": stage["stage"],
                    "ranks": stage["ranks"],
                    "layers": stage["layers"],
                    "round": _scaled(stage["step"], spr),
                    "metrics": derived_metrics(_scaled(stage["step"], spr)),
                }
                for stage in data.get("stages", [])
            ]
            for side, data, spr in (("a", left, spr_a), ("b", right, spr_b))
        }
        ideal_a = ideal_values(round_a, factor, comm_scale)
        ideal_total = sum(ideal_a.values())
        phases[phase] = {
            "unit": "µs per generated token, mean over GPUs",
            "steps_per_round": {"a": spr_a, "b": spr_b},
            "sequences_per_step": {
                "a": left.get("sequences_per_step"),
                "b": right.get("sequences_per_step"),
            },
            "steps": {"a": left["steps"], "b": right["steps"]},
            "round_us": {"a": total_a, "b": total_b},
            "speedup": speedup,
            "ideal_speedup": 1 / factor,
            "comm_scale": comm_scale,
            "comm_source": comm_source,
            # Always the larger run relative to the smaller one.
            "scaling_efficiency": (
                (speedup * factor) ** (1 if factor <= 1 else -1) if speedup else None
            ),
            "linear_us": factor * total_a,
            "ideal_us": ideal_total,
            "best_speedup": total_a / ideal_total if ideal_total else None,
            "round_delta_se_us": noise,
            "round": {"a": round_a, "b": round_b},
            "waterfall": critical.waterfall(round_a, round_b),
            "change": {c: round_b[c] - ideal_a[c] for c in CATEGORIES},
            "metrics": {
                "a": derived_metrics(round_a),
                "b": derived_metrics(round_b),
                "ideal": derived_metrics(ideal_a),
            },
            "non_layer": {
                "a": _scaled(_non_layer(left), spr_a),
                "b": _scaled(_non_layer(right), spr_b),
            },
            "layer_sum": layer_sum,
            "pillars": {
                "a": _pillars(round_a),
                "b": _pillars(round_b),
                "ideal": _pillars(ideal_a),
            },
            "ranks": {"a": _rank_rows(left, spr_a), "b": _rank_rows(right, spr_b)},
            "work": {"a": work_model(base, phase), "b": work_model(target, phase)},
            "diagnostics": {
                "a": left.get("diagnostics", {}),
                "b": right.get("diagnostics", {}),
            },
            "timeline": {
                "a": left.get("token_timeline"),
                "b": right.get("token_timeline"),
            },
            "stages": stages,
            "layers": layers,
            "collectives": _collective_changes(
                left.get("collectives", []), right.get("collectives", []), spr_a, spr_b
            ),
            "kernels": _kernel_changes(
                left.get("kernels", []),
                right.get("kernels", []),
                spr_a,
                spr_b,
                factor,
                comm_scale,
            ),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "same_gpus" if head_a["gpus"] == head_b["gpus"] else "scaling",
        "factor": factor,
        "a": head_a,
        "b": head_b,
        "gap": gap.build(
            head_a,
            head_b,
            phases.get("decode"),
            {"a": _hardware(base, machines[0]), "b": _hardware(target, machines[1])},
        ),
        "phases": phases,
    }


def _collective_changes(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    spr_a: float,
    spr_b: float,
) -> list[dict[str, Any]]:
    def per_round(row: dict[str, Any] | None, spr: float) -> dict[str, Any] | None:
        if row is None:
            return None
        count = row["count_per_step"] * spr
        return {
            "count": count,
            "duration_us": row["duration_us_mean"],
            "xfer_us": row["xfer_us_mean"],
            "wait_us": row["wait_us_mean"],
            "total_us": count * row["duration_us_mean"],
        }

    index_a = {(row["dim"], row["op"], row["role"]): row for row in rows_a}
    index_b = {(row["dim"], row["op"], row["role"]): row for row in rows_b}
    keys = sorted(
        index_a.keys() | index_b.keys(),
        key=lambda key: _collective_order(
            {"dim": key[0], "op": key[1], "role": key[2]}
        ),
    )
    return [
        {
            "dim": dim,
            "op": op,
            "role": role,
            "a": per_round(index_a.get((dim, op, role)), spr_a),
            "b": per_round(index_b.get((dim, op, role)), spr_b),
        }
        for dim, op, role in keys
    ]


def _kernel_changes(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    spr_a: float,
    spr_b: float,
    factor: float,
    comm_scale: float | None = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    index_a = {(row["kind"], row["name"]): row for row in rows_a}
    index_b = {(row["kind"], row["name"]): row for row in rows_b}
    rows = []
    for key in index_a.keys() | index_b.keys():
        before, after = index_a.get(key), index_b.get(key)
        us_a = before["us_per_step"] * spr_a if before else 0.0
        us_b = after["us_per_step"] * spr_b if after else 0.0
        scale = factor if key[0] in SCALES_WITH_GPUS else 1.0
        if key[0] == "comm" and comm_scale is not None:
            scale = comm_scale
        rows.append(
            {
                "kind": key[0],
                "name": key[1],
                "a_us": us_a,
                "b_us": us_b,
                "change_us": us_b - scale * us_a,
                "a_calls": before["calls_per_step"] * spr_a if before else 0.0,
                "b_calls": after["calls_per_step"] * spr_b if after else 0.0,
                "status": (
                    "B only"
                    if before is None
                    else "A only" if after is None else "both"
                ),
            }
        )
    rows.sort(key=lambda row: -abs(row["change_us"]))
    return rows[:limit]


def _decoder_layers(segments: Sequence[str]) -> list[str]:
    return [label for label in segments if re.fullmatch(r"L\d+", label)]


def _ms(us: float) -> str:
    return f"{us / 1000:.2f} ms"


def _transfer_text(data: dict[str, Any]) -> str:
    if data["comm_scale"] is None:
        return "communication unchanged (no model for this pair)"
    basis = {
        "measured": " (measured on this machine)",
        "fit": " (fitted to measurements of this machine)",
        "ring": " (ring data volume)",
    }.get(data["comm_source"], "")
    return f"transfers × {data['comm_scale']:.3g}{basis}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _group_values(values: dict[str, float]) -> dict[str, float]:
    return {name: sum(values[c] for c in members) for name, members in GROUPS}


def analysis_findings(result: dict[str, Any]) -> list[dict[str, str]]:
    """Rule-based findings of one run; every number comes from the result."""
    quality, meta = result["quality"], result["meta"]
    findings: list[dict[str, str]] = []

    def add(severity: str, text: str) -> None:
        findings.append({"severity": severity, "text": text})

    if meta["world_size"] < 2:
        add(
            "warning",
            "Only one rank has GPU kernels and step annotations; no communication can be attributed.",
        )
    if meta.get("replicas", 1) > 1:
        add(
            "warning",
            f"{meta['replicas']} data-parallel engines found; only engine 0 is analyzed (DP attribution is not validated yet).",
        )
    for phase, data in result["phases"].items():
        spr = steps_per_round(result, phase)
        step = data["mean"][STEP_KEY]
        derived = derived_metrics(_scaled(step, spr))
        total = derived["total_us"]
        if not total:
            continue
        unit = "generated token" if spr != 1 else "step"
        add(
            "finding",
            f"{phase}: {_ms(total)} per {unit} ({data['steps']} steps of "
            f"{data['sequences_per_step']:.0f} sequences"
            + (f", {spr:.0f} engine steps per token" if spr != 1 else "")
            + f"): compute {_pct(derived['compute_share'])}, communication {_pct(derived['comm_share'])} "
            f"of which {_pct(derived['overlap_ratio'])} hidden by compute, exposed communication "
            f"{_pct(derived['exposed_comm_share'])}, pipeline bubble {_pct(derived['bubble_share'])}, "
            f"idle {_pct(derived['idle_share'])}.",
        )
        stages = data.get("stages") or []
        if len(stages) > 1:
            busy = [
                (
                    stage["stage"],
                    (
                        stage["derived"]["total_us"]
                        - stage["step"]["bubble"]
                        - stage["step"]["idle"]
                    )
                    * spr,
                )
                for stage in stages
            ]
            slow = max(busy, key=lambda item: item[1])
            add(
                "finding",
                f"{phase}: pipeline stages are busy "
                + ", ".join(f"S{stage} {_ms(value)}" for stage, value in busy)
                + f" per generated token; stage {slow[0]} has the highest busy time, not proof of a bottleneck "
                f"(bubble {_ms(step['bubble'] * spr)} per GPU and token).",
            )
        tp_rows = [
            row
            for row in data.get("collectives", [])
            if row["dim"] == "tp" and row["op"] == "all_reduce"
        ]
        if tp_rows:
            count = sum(row["count_per_step"] for row in tp_rows) * spr
            mean = sum(
                row["count_per_step"] * row["duration_us_mean"] for row in tp_rows
            ) / sum(row["count_per_step"] for row in tp_rows)
            add(
                "finding",
                f"{phase}: {count:.0f} TP all-reduces per {unit} and GPU, {mean:.1f} µs each on average "
                f"({_ms(count * mean)} per {unit})"
                + (
                    "; they run on the compute stream, so their time adds directly to the step."
                    if not quality.get("streams", {}).get("comm_on_separate_stream")
                    else "."
                ),
            )
        layers = _decoder_layers(data["segments"])
        if len(layers) >= 2:
            totals = {
                label: sum(data["mean"][label].values()) * spr for label in layers
            }
            median = statistics.median(totals.values())
            outliers = [
                label
                for label, value in totals.items()
                if abs(value - median) > 0.1 * median
            ]
            text = (
                f"{phase}: decoder layers take {min(totals.values()):.0f}-{max(totals.values()):.0f} µs "
                f"per {unit} on the GPUs of their stage (median {median:.0f} µs)"
            )
            if outliers:
                text += "; >10% from median: " + ", ".join(
                    f"{label} {totals[label]:.0f} µs" for label in outliers[:6]
                )
            add("finding", text + ".")
        contention = data.get("contention") or {}
        inflated = [
            row
            for row in contention.get("ops", [])
            if (row["inflation_ratio"] or 0) >= CONTENTION_INFLATION
        ]
        if inflated or (contention.get("concurrent_comm_share", 0) >= CONTENTION_SHARE):
            text = (
                f"{phase}: communication on different streams runs at the same time for "
                f"{_ms(contention['concurrent_comm_us'] * spr)} per {unit} and GPU "
                f"({_pct(contention['concurrent_comm_share'])} of the step, "
                f"{_pct(contention['share_of_comm_busy'])} of the time any communication is active)"
            )
            if contention["pairs"]:
                text += ", mostly " + contention["pairs"][0]["pair"]
            if inflated:
                worst = max(inflated, key=lambda row: row["inflation_ratio"])
                text += (
                    f"; {worst['op']} takes {worst['alone_median_us']:.1f} µs alone but "
                    f"{worst['concurrent_median_us']:.1f} µs while another stream communicates "
                    f"({worst['inflation_ratio']:.1f}x inflation, {worst['alone_count']} alone / "
                    f"{worst['concurrent_count']} concurrent calls)"
                )
            add("finding", text + ".")
    distortion = _profiler_text(run_header(result), "Profiler: ")
    if distortion:
        add("warning", distortion)
    for item in quality.get("outlier_steps") or []:
        add(
            "warning",
            f"One {item['phase']} step took {_ms(item['wall_us'])}, more than "
            f"{OUTLIER_STEP_FACTOR:.0f}x the phase median {_ms(item['phase_median_us'])}; "
            "excluded from filtered attribution, retained in raw_step_us_series.",
        )
    if quality.get("causality_violations_over_tolerance"):
        add(
            "warning",
            f"{quality['causality_violations_over_tolerance']} of {quality['collectives_checked']} collectives end on one "
            f"rank before another rank starts them (max {quality['causality_violation_us_max']:.1f} µs): rank clocks are "
            "misaligned by at least that much.",
        )
    offset = quality.get("residual_clock_offset_us_max_abs") or 0.0
    if offset > 10:
        add(
            "warning",
            f"After {quality['alignment']['method']} alignment, rank clocks still differ by up to {offset:.1f} µs. "
            "Wait and transfer use kernel durations and are unaffected; cross-rank start times are off by that much.",
        )
    if quality.get("comm_count_mismatch_rank_steps"):
        add(
            "warning",
            f"{quality['comm_count_mismatch_rank_steps']} rank-steps have collectives that could not be matched across ranks; their time is reported as unmatched.",
        )
    if quality.get("unsegmented_rank_steps"):
        add(
            "warning",
            f"{quality['unsegmented_rank_steps']} rank-steps have fewer TP all-reduces than their stage's layers need "
            f"(expected {quality.get('expected_markers_per_step')}) and are reported as `unsegmented`; check num_layers.",
        )
    return findings


def paired_throughput(pairs: Sequence[tuple[dict, dict]]) -> dict:
    """Exact two-sided sign interval for the median of independent paired ratios."""
    reference = pairs[0]
    seen = set()
    measurements = set()
    ratios = []
    runs = []
    for left, right in pairs:
        issues = comparison_issues(left, right)
        if issues:
            raise ValueError("Incomparable pair: " + ", ".join(issues))
        for header, baseline in zip((left, right), reference):
            run = header.get("run")
            if not run or run in seen:
                raise ValueError("Each pair needs unique run identifiers")
            seen.add(run)
            identity = header.get("measurement_id")
            if not identity or identity in measurements:
                raise ValueError("Each pair needs unique measurement fingerprints")
            measurements.add(identity)
            if any(
                header.get(key) != baseline.get(key)
                for key in ("model", "concurrency", "topology", "deployment", "gpus")
            ) or header["workload"] | {"--seed": None} != baseline["workload"] | {
                "--seed": None
            }:
                raise ValueError("Configuration changed across pairs")
            speed = header["bench"].get("output_tok_s")
            if not speed or speed <= 0 or not math.isfinite(speed):
                raise ValueError("Each run needs positive timed throughput")
        ratios.append(right["bench"]["output_tok_s"] / left["bench"]["output_tok_s"])
        runs.append([left["run"], right["run"]])
    ordered = sorted(ratios)
    count = len(ordered)
    tail = 0
    interval = None
    for index in range(count // 2):
        tail += math.comb(count, index)
        if 40 * tail > 2**count:
            break
        interval = [ordered[index], ordered[-index - 1]]
    return {
        "runs": runs,
        "ratios": ratios,
        "median": statistics.median(ratios),
        "ci95": interval,
    }


def timed_findings(
    result: dict[str, Any], language: str = "en"
) -> list[dict[str, str]]:
    a, b = result["a"], result["b"]
    zh = language == "zh"
    findings: list[dict[str, str]] = []

    def add(kind: str, text: str, severity: str = "finding") -> None:
        findings.append({"severity": severity, "kind": kind, "text": text})

    issues = comparison_issues(a, b)
    paired = result.get("paired_throughput")
    if paired:
        count = len(paired["ratios"])
        text = (
            f"{count} 对计时吞吐变化中位数"
            if zh
            else f"Median throughput change over {count} timed pairs"
        ) + f": {paired['median'] - 1:+.1%}"
        if paired["ci95"]:
            low, high = paired["ci95"]
            text += f" (95% CI: {low - 1:+.1%} … {high - 1:+.1%})"
        else:
            text += (
                "；不足 6 对，不报告 95% 置信区间。"
                if zh
                else "; fewer than 6 pairs, no 95% interval."
            )
        text += (
            " 以下数据仅对应第一对。"
            if zh
            else " Details below refer to the first pair only."
        )
        add("confidence", text)
    if issues:
        prefix = (
            "不判断快慢，以下信息不同或缺失："
            if zh
            else "No speed verdict. Mismatched or missing: "
        )
        add("comparability", prefix + ", ".join(issues), "warning")
    speed_a, speed_b = a["bench"].get("output_tok_s"), b["bench"].get("output_tok_s")
    if speed_a and speed_b:
        verified = all(
            header.get("timing_source") == "profiler_off" for header in (a, b)
        )
        prefix = (
            ("计时轮（关闭 profiler）" if verified else "观测值（计时来源未知）")
            if zh
            else (
                "Timed benchmark (profiler off)"
                if verified
                else "Observed benchmark (timing source unknown)"
            )
        )
        text = (
            f"{prefix}：B {speed_b:.2f} 对 A {speed_a:.2f} 输出 tok/s"
            if zh
            else f"{prefix}: B ({b['parallel']}) {speed_b:.2f} vs A ({a['parallel']}) "
            f"{speed_a:.2f} output tok/s"
        )
        if not issues:
            text += f", {speed_b / speed_a - 1:+.1%}"
        tpot_a, tpot_b = a["bench"].get("tpot_ms_mean"), b["bench"].get("tpot_ms_mean")
        if tpot_a and tpot_b:
            text += (
                f"；平均 TPOT {tpot_b:.2f} 对 {tpot_a:.2f} ms"
                if zh
                else f"; mean TPOT {tpot_b:.2f} vs {tpot_a:.2f} ms"
            )
        add("speed", text + ".")
        if not issues and not paired:
            add(
                "confidence",
                (
                    "仅一对计时结果，不能估计跨轮置信区间。"
                    if zh
                    else "One timed pair; no run-to-run confidence interval."
                ),
            )
    else:
        add(
            "comparability",
            (
                "缺少计时轮吞吐，Trace 仅供分析，不判断快慢。"
                if zh
                else "Missing timed throughput. Trace only; no speed verdict."
            ),
            "warning",
        )
    first, second = a.get("deployment") or {}, b.get("deployment") or {}
    changes = [
        key
        for key in sorted(first.keys() | second.keys())
        if key not in first or key not in second or first[key] != second[key]
    ]
    if changes:
        add(
            "comparability",
            ("请核对部署差异：" if zh else "Check deployment differences: ")
            + ", ".join(changes),
            "warning",
        )
    for header, label in ((a, "A"), (b, "B")):
        distortion = _profiler_text(header, f"In {label} ")
        if distortion:
            if zh:
                distortion = f"{label} 采样轮相对计时轮的吞吐变化：{-profiler_slowdown(header):+.1%}。随机种子和采样都可能影响结果，不能用 trace 判断快慢。"
            add("profiler", distortion, "warning")
        summary = header.get("decode_summary") or {}
        if summary.get("excluded_indices"):
            positions = ", ".join(
                str(index + 1) for index in summary["excluded_indices"]
            )
            add(
                "outlier",
                (
                    f"{label} 过滤了第 {positions} 个 decode step。全量均值 / 中位数 / 过滤后均值："
                    if zh
                    else f"{label} excluded decode steps (1-based): {positions}. Full mean / median / filtered mean: "
                )
                + " / ".join(
                    _ms(summary[key])
                    for key in ("all_mean_us", "median_us", "filtered_mean_us")
                ),
                "warning",
            )
    return findings


def compare_findings(result: dict[str, Any]) -> list[dict[str, str]]:
    """Rule-based explanation of a comparison; every number comes from it."""
    a, b = result["a"], result["b"]
    same = result["mode"] == "same_gpus"
    findings = timed_findings(result)

    def add(kind: str, text: str) -> None:
        findings.append({"severity": "finding", "kind": kind, "text": text})

    for phase, data in result["phases"].items():
        total_a, total_b = data["round_us"]["a"], data["round_us"]["b"]
        if not total_a or not total_b:
            continue
        if same:
            delta = total_b - total_a
            text = (
                f"{phase}: in the profiled trace B ({b['parallel']}) needs {_ms(total_b)} per generated token vs "
                f"A ({a['parallel']}) {_ms(total_a)}: {delta / total_a:+.1%}"
            )
        else:
            text = (
                f"{phase}: in the profiled trace {a['parallel']} ({a['gpus']} GPUs) → {b['parallel']} ({b['gpus']} GPUs) changes the time "
                f"per generated token from {_ms(total_a)} to {_ms(total_b)}: speedup {data['speedup']:.2f}x vs linear "
                f"{data['ideal_speedup']:.2f}x (scaling efficiency {_pct(data['scaling_efficiency'])}); with the compute "
                f"shared by the GPUs, {_transfer_text(data)} and waiting, pipeline wait and idle as in A, B would need "
                f"{_ms(data['ideal_us'])}, at best {data['best_speedup']:.2f}x"
            )
        noise = data.get("round_delta_se_us")
        if noise:
            gap = abs(total_b - data["ideal_us"])
            text += (
                f"; the gap is {gap / noise:.1f}x the step-to-step standard error"
                + ("" if gap >= 2 * noise else " (within noise)")
            )
        add("headline", text + ".")
        factor = result["factor"]
        pillars = data["pillars"]
        ideal = pillars["ideal"]
        add(
            "bridge",
            f"{phase}: per GPU and generated token"
            + (
                ""
                if same
                else f" (B's ideal: A's compute × {factor:.3g}, {_transfer_text(data)}, the rest as in A)"
            )
            + ", "
            + ", ".join(
                f"{PILLAR_LABELS[name]} {_ms(ideal[name])} → {_ms(pillars['b'][name])} "
                f"({(pillars['b'][name] - ideal[name]) / 1000:+.2f} ms)"
                for name, _ in PILLARS
                if max(pillars["a"][name], pillars["b"][name]) >= 1
            )
            + ".",
        )
        if data["layers"]:
            pieces = []
            for name, values in (
                (
                    f"the {len(data['layers'])} decoder layer"
                    + ("s" if len(data["layers"]) != 1 else ""),
                    data["layer_sum"],
                ),
                (
                    "the work outside them (embedding, LM head, sampling, "
                    "pipeline hand-off and bubble)",
                    data["non_layer"],
                ),
            ):
                group_a = _group_values(
                    ideal_values(values["a"], result["factor"], data["comm_scale"])
                )
                group_b = _group_values(values["b"])
                moved = {group: group_b[group] - group_a[group] for group in group_a}
                detail = ", ".join(
                    f"{group} {value / 1000:+.2f} ms"
                    for group, value in sorted(
                        moved.items(), key=lambda item: -abs(item[1])
                    )[:2]
                    if abs(value) >= 1
                )
                pieces.append(
                    f"{name} {sum(moved.values()) / 1000:+.2f} ms"
                    + (f" ({detail})" if detail else "")
                )
            add("split", f"{phase}: by location, " + "; ".join(pieces) + ".")
        for side, label in (("a", "A"), ("b", "B")):
            stages = data["stages"][side]
            if len(stages) > 1:
                busy = [
                    (
                        stage["stage"],
                        stage["metrics"]["total_us"]
                        - stage["round"]["bubble"]
                        - stage["round"]["idle"],
                    )
                    for stage in stages
                ]
                slow = max(busy, key=lambda item: item[1])
                add(
                    "pipeline",
                    f"{phase}: in {label} the stages are busy "
                    + ", ".join(f"S{stage} {_ms(value)}" for stage, value in busy)
                    + f" per generated token; S{slow[0]} has the highest busy time. Estimated bubble: "
                    f"{_ms(data['round'][side]['bubble'])} per GPU and token.",
                )
        work_a, work_b = data["work"]["a"], data["work"]["b"]
        round_a, round_b = data["round"]["a"], data["round"]["b"]
        if round_a["gemm"] and round_b["gemm"] and work_a["weight_share"]:
            add(
                "compute",
                f"{phase}: one GPU reads {work_a['weight_share']:.1%} of the decoder weights per "
                f"token in A ({_work_text(work_a)}) and {work_b['weight_share']:.1%} in B "
                f"({_work_text(work_b)}), ×{work_b['weight_share'] / work_a['weight_share']:.2f}; "
                f"its GEMM time per token goes {_ms(round_a['gemm'])} → {_ms(round_b['gemm'])} "
                f"(×{round_b['gemm'] / round_a['gemm']:.2f}). KV-cache reads per GPU "
                f"×{work_b['kv_share'] / work_a['kv_share']:.2f}, attention "
                f"{_ms(round_a['attention'])} → {_ms(round_b['attention'])}"
                + (
                    f" (×{round_b['attention'] / round_a['attention']:.2f})"
                    if round_a["attention"]
                    else ""
                )
                + ".",
            )
        layer_reduces = _merged_collectives(
            data["collectives"],
            lambda row: row["dim"] == "tp"
            and row["op"] == "all_reduce"
            and row["role"] in ("attention", "mlp", "layers"),
        )
        if layer_reduces["a"] and layer_reduces["b"]:
            sizes = [work["allreduce_bytes"] for work in (work_a, work_b)]
            add(
                "communication",
                f"{phase}: TP all-reduce inside the layers, per GPU and token: "
                + "; ".join(
                    f"{label} {stats['count']:.0f} × {stats['duration_us']:.1f} µs "
                    f"(transfer {stats['xfer_us']:.1f} + wait {stats['wait_us']:.1f}) = "
                    f"{_ms(stats['total_us'])} among {work['tp']} GPUs"
                    for label, stats, work in (
                        ("A", layer_reduces["a"], work_a),
                        ("B", layer_reduces["b"], work_b),
                    )
                )
                + (
                    f"; estimated message {sizes[0] / 1024:.0f} → {sizes[1] / 1024:.0f} KiB"
                    if all(sizes)
                    else ""
                )
                + ".",
            )
        others = [
            row
            for row in data["collectives"]
            if row["dim"] != "pp"
            and not (
                row["op"] == "all_reduce"
                and row["role"] in ("attention", "mlp", "layers")
            )
            and abs(
                (row["b"] or {}).get("total_us", 0.0)
                - (row["a"] or {}).get("total_us", 0.0)
            )
            >= 50
        ]
        if others:
            add(
                "communication",
                f"{phase}: other collectives per GPU and token: "
                + "; ".join(
                    f"{row['dim'].upper()} {row['op'].replace('_', '-')} ({row['role']}) "
                    + ", ".join(
                        f"{label} {stats['count']:.1f} × {stats['duration_us']:.1f} µs"
                        for label, stats in (("A", row["a"]), ("B", row["b"]))
                        if stats
                    )
                    for row in others
                )
                + ".",
            )
        if data["round"]["b"]["pp_xfer"] or data["round"]["a"]["pp_xfer"]:
            add(
                "communication",
                f"{phase}: exposed pipeline transfer is {data['round']['a']['pp_xfer']:.0f} µs (A) vs "
                f"{data['round']['b']['pp_xfer']:.0f} µs (B) per generated token; the stage hand-off itself is cheap, "
                "the cost of pipelining is the bubble.",
            )
        kernels = data.get("kernels") or []
        if kernels:
            add(
                "kernels",
                f"{phase}: kernels with the largest change per generated token"
                + ("" if same else " against B's ideal")
                + ": "
                + ", ".join(
                    f"{_kernel_name(row['name'], 60)} {row['change_us']:+.0f} µs"
                    for row in kernels[:3]
                )
                + ".",
            )
        layers = [row for row in data["layers"] if row["change_us"] is not None]
        if layers:
            changes = [row["change_us"] for row in layers]
            add(
                "layers",
                f"{phase}: per decoder layer, its share of the time per generated token changes by {min(changes):+.0f} to "
                f"{max(changes):+.0f} µs (median {statistics.median(changes):+.0f} µs)"
                + ("" if same else " against B's ideal")
                + ".",
            )
    return findings


def _work_text(work: dict[str, Any]) -> str:
    layers = work.get("layers_per_gpu")
    return (
        (f"{layers:.0f} layers × " if layers else "")
        + f"1/{work['tp']} of each matrix × {work['steps_per_token']:g} step(s) per token"
    )


def _merged_collectives(
    rows: Sequence[dict[str, Any]], keep: Any
) -> dict[str, dict[str, float] | None]:
    """Sum of several collective rows per side: calls, mean time per call."""
    merged: dict[str, dict[str, float] | None] = {}
    for side in ("a", "b"):
        items = [row[side] for row in rows if keep(row) and row[side]]
        count = sum(item["count"] for item in items)
        merged[side] = (
            {
                "count": count,
                "duration_us": sum(i["count"] * i["duration_us"] for i in items)
                / count,
                "xfer_us": sum(i["count"] * i["xfer_us"] for i in items) / count,
                "wait_us": sum(i["count"] * i["wait_us"] for i in items) / count,
                "total_us": sum(i["total_us"] for i in items),
            }
            if count
            else None
        )
    return merged


def _kernel_name(name: str, limit: int = 90) -> str:
    return name if len(name) <= limit else name[: limit - 1] + "…"


def _int_arg(cfg: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = cfg.get(key)
        if isinstance(value, str) and value.isdigit():
            value = int(value)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


_BENCH_FIELDS = {
    "failed": r"Failed requests:\s+([\d.]+)",
    "requests": r"Successful requests:\s+([\d.]+)",
    "output_tok_s": r"Output token throughput \(tok/s\):\s+([\d.]+)",
    "request_s": r"Request throughput \(req/s\):\s+([\d.]+)",
    "ttft_ms_mean": r"Mean TTFT \(ms\):\s+([\d.]+)",
    "tpot_ms_mean": r"Mean TPOT \(ms\):\s+([\d.]+)",
    "tpot_ms_median": r"Median TPOT \(ms\):\s+([\d.]+)",
    "itl_ms_mean": r"Mean ITL \(ms\):\s+([\d.]+)",
    "itl_ms_median": r"Median ITL \(ms\):\s+([\d.]+)",
    "generated": r"Total generated tokens:\s+([\d.]+)",
}


def _benchmark_record(run_dir: Path, name: str) -> tuple[dict[str, float], str | None]:
    try:
        with (run_dir / name).open("rb") as source:
            fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
            size = source.seek(0, 2)
            source.seek(max(0, size - 200_000))
            text = source.read().decode("utf-8", errors="replace")
    except OSError:
        return {}, None
    metrics = {}
    for key, pattern in _BENCH_FIELDS.items():
        matches = re.findall(pattern, text)
        if matches:
            metrics[key] = float(matches[-1])
    return metrics, fingerprint


def bench_metrics(run_dir: Path, name: str = "vllm_bench.log") -> dict[str, float]:
    return _benchmark_record(run_dir, name)[0]


def _config_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "float8_e4m3fn": 1}


def warmed_up(run_dir: Path) -> bool:
    try:
        log = (Path(run_dir) / "vap_log.txt").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return False
    return "Warm-up finished" in log


def run_model_info(run_dir: Path) -> dict[str, Any]:
    """Model, parallel layout, decode concurrency and decoder layer count from
    a VAP run's config.json, the model's Hugging Face config.json and the
    benchmark log."""
    timed, identity = _benchmark_record(run_dir, "vllm_bench.log")
    profiled, profile_id = _benchmark_record(run_dir, "vllm_bench_profile.log")
    # The capture load may be cut short, so its log need not contain a summary.
    separate = bool(timed.get("output_tok_s") and profile_id and identity != profile_id)
    info: dict[str, Any] = {
        "model": None,
        "tensor_parallel": None,
        "topology": None,
        "parallel": None,
        "num_layers": None,
        "model_shape": None,
        "concurrency": None,
        "bench": timed,
        "bench_profiled": profiled,
        "measurement_id": identity,
        "timing_source": "profiler_off" if separate else "unknown",
        "workload": {},
        "deployment": {},
    }
    try:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        model_cfg = config["model_cfg"]
        info["model"] = model_cfg["model_name"]
        deploy = config.get("vllm_deploy_cfg") or {}
        bench = config.get("vllm_bench_cfg") or {}
        container = config.get("container_cfg") or {}
        profile = config.get("profiler_cfg") or {}
        if profile.get("enable", True) and profile.get("capture_mode") == "mixed":
            info["mixed_request_rate"] = profile.get("mixed_request_rate", 50)
        if "--profile" in bench:
            info["timing_source"] = "profiled"
        elif timed and (config.get("profiler_cfg") or {}).get("enable") is False:
            info["timing_source"] = "profiler_off"
        info["workload"] = {
            key: bench[key]
            for key in (
                "--dataset-name",
                "--dataset-path",
                "--num-prompts",
                "--max-concurrency",
                "--random-input-len",
                "--random-output-len",
                "--random-range-ratio",
                "--request-rate",
                "--seed",
                "--endpoint",
                "--backend",
            )
            if key in bench
        }
        # The default of vllm bench serve.
        info["workload"].setdefault("--seed", 0)
        # Without it the first wave also measured the compiling of the kernels.
        if warmed_up(run_dir):
            info["workload"]["warm-up"] = "yes"
        ignored = {
            "--save-result",
            "--save-detailed",
            "--result-dir",
            "--result-filename",
            "--host",
            "--port",
            "--percentile-metrics",
            "--metric-percentiles",
            "--disable-tqdm",
        }
        for key in bench.keys() - info["workload"].keys() - ignored:
            info["workload"][key] = _config_digest(bench[key])
        info["workload"]["--dtype"] = deploy.get("--dtype", "auto")
        info["workload"]["--quantization"] = deploy.get("--quantization")
        info["workload"]["--kv-cache-dtype"] = deploy.get("--kv-cache-dtype", "auto")
        info["deployment"] = {
            key: container.get(key) for key in ("image_name", "image_tag", "devices")
        }
        info["deployment"].update(
            {
                key: deploy.get(key)
                for key in (
                    "--max-num-seqs",
                    "--max-model-len",
                    "--gpu-memory-utilization",
                    "--kv-cache-memory-bytes",
                    "--max-num-batched-tokens",
                )
            }
        )
        info["deployment"]["runner"] = (container.get("env_vars") or {}).get(
            "VLLM_USE_V2_MODEL_RUNNER"
        )
        for key in (
            deploy.keys()
            - info["deployment"].keys()
            - {"--host", "--port", "--dtype", "--kv-cache-dtype", "--quantization"}
        ):
            info["deployment"][key] = _config_digest(deploy[key])
        for key in container.keys() - info["deployment"].keys() - {"env_vars"}:
            info["deployment"][f"container.{key}"] = _config_digest(container[key])
        # Names are shown, values may be secrets.
        for key, value in (container.get("env_vars") or {}).items():
            if key != "VLLM_USE_V2_MODEL_RUNNER":
                info["deployment"][f"env.{key}"] = _config_digest(value)
        for key in ("distributed_cfg", "model_cfg"):
            info["deployment"][key] = _config_digest(config.get(key))
        tp, pp, dp, ep = parallel_sizes(deploy)
        topology = Topology(tp, pp, dp, ep)
        info["tensor_parallel"] = tp
        info["topology"] = asdict(topology)
        info["parallel"] = topology.label
        limits = [
            _int_arg(bench, "--max-concurrency"),
            _int_arg(bench, "--num-prompts"),
            _int_arg(deploy, "--max-num-seqs"),
        ]
        known = [value for value in limits if value]
        info["concurrency"] = min(known) if known else None
        # A run on another machine brings its model description back with it.
        source = Path(run_dir) / "model_config.json"
        if not source.is_file():
            model_dir = Path(model_cfg["model_path"]) / model_cfg["model_name"]
            source = model_dir / "config.json"
        hf_config = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return info
    for section in (
        hf_config,
        hf_config.get("text_config"),
        hf_config.get("llm_config"),
    ):
        layers = section.get("num_hidden_layers") if isinstance(section, dict) else None
        if isinstance(layers, int) and layers > 0:
            info["num_layers"] = layers
            dtype = str(
                section.get("torch_dtype")
                or section.get("dtype")
                or hf_config.get("torch_dtype")
                or hf_config.get("dtype")
                or ""
            )
            heads, hidden = (
                section.get(k) for k in ("num_attention_heads", "hidden_size")
            )
            info["model_shape"] = {
                "head_dim": section.get("head_dim")
                or (hidden // heads if heads and hidden else None),
                "experts": section.get("num_experts")
                or section.get("num_local_experts")
                or section.get("n_routed_experts"),
                "hidden_size": section.get("hidden_size"),
                "attention_heads": section.get("num_attention_heads"),
                "kv_heads": section.get("num_key_value_heads")
                or section.get("num_attention_heads"),
                "dtype_bytes": DTYPE_BYTES.get(dtype.replace("torch.", "")),
                "experts_per_token": section.get("num_experts_per_tok"),
                "expert_width": section.get("moe_intermediate_size"),
                "layer_types": section.get("layer_types"),
            }
            break
    return info


def rank_from_name(name: str) -> int | None:
    match = _RANK_RE.search(name)
    return int(match.group(1)) if match else None


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value).replace("|", "\\|")


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|"
        + "|".join("---" if index == 0 else "---:" for index in range(len(headers)))
        + "|",
    ]
    lines += ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return [*lines, ""]


def _share(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}"


def layer_row(label: str, values: dict[str, float]) -> list[Any]:
    """Wall, compute, comm, compute %, comm %, overlap %, overlap µs, exposed µs,
    exposed %, bubble, idle of one segment."""
    m = derived_metrics(values)
    return [
        label,
        m["total_us"],
        m["compute_us"],
        m["comm_us"],
        _share(m["compute_share"]),
        _share(m["comm_share"]),
        _share(m["overlap_ratio"]),
        m["overlap_us"],
        m["exposed_comm_us"],
        _share(m["exposed_comm_share"]),
        m["bubble_us"],
        m["idle_us"],
    ]


def _contention_markdown(
    contention: dict[str, Any], spr: float, unit: str
) -> list[str]:
    lines = [
        "### Multi-stream communication contention",
        "",
        f"Communication on two or more streams of one GPU is active at the same time for "
        f"{contention['concurrent_comm_us'] * spr:.1f} µs {unit} "
        f"({_share(contention['concurrent_comm_share'])}% of the step, "
        f"{_share(contention['share_of_comm_busy'])}% of the time any communication is active).",
        "",
    ]
    lines += _md_table(
        ["Concurrent operations", "µs", "Share of step %"],
        [
            [row["pair"], row["us_per_step"] * spr, _share(row["share_of_step"])]
            for row in contention["pairs"]
        ],
    )
    lines += _md_table(
        [
            "Op",
            "Alone calls",
            "Concurrent calls",
            "Alone median µs",
            "Concurrent median µs",
            "Inflation x",
        ],
        [
            [
                row["op"],
                row["alone_count"],
                row["concurrent_count"],
                row["alone_median_us"],
                row["concurrent_median_us"],
                row["inflation_ratio"],
            ]
            for row in contention["ops"]
        ],
    )
    return lines


LAYER_HEADERS = [
    "Segment",
    "Wall µs",
    "Compute µs",
    "Comm µs",
    "Compute %",
    "Comm %",
    "Overlap %",
    "Overlap µs",
    "Exposed µs",
    "Exposed %",
    "Bubble µs",
    "Idle µs",
]


def render_analysis_markdown(result: dict[str, Any]) -> str:
    meta, quality = result["meta"], result["quality"]
    lines = [
        f"# Compute vs communication: {meta.get('model') or 'unknown model'}, {meta.get('parallel') or 'TP' + str(meta['world_size'])}",
        "",
    ]
    source = meta.get("run_dir") or meta.get("trace_dir")
    if source:
        lines += [f"Source: `{source}`", ""]
    lines += ["## Findings", ""]
    for item in analysis_findings(result):
        prefix = "**Warning:** " if item["severity"] == "warning" else ""
        lines.append(f"- {prefix}{item['text']}")
    for phase, data in result["phases"].items():
        spr = steps_per_round(result, phase)
        unit = "per generated token" if spr != 1 else "per step"
        step = _scaled(data["mean"][STEP_KEY], spr)
        total = sum(step.values())
        lines += [
            "",
            f"## Phase `{phase}`: {data['steps']} steps, {data['sequences_per_step']:.0f} sequences each",
            "",
        ]
        for path_line in critical.report(data.get("token_timeline")):
            lines.append("- " + path_line)
        scan = data.get("diagnostics", {})
        candidates = diagnostics.impact_brief(scan) + diagnostics.brief(scan)
        if candidates:
            lines += [
                "### Screening signals (local durations, not additive savings)",
                "",
            ]
            lines.extend("- " + item for item in candidates)
            lines.append("")
        lines += [f"### Time breakdown (µs {unit}, mean over GPUs)", ""]
        lines += _md_table(
            ["Category", "µs", "Share %"],
            [
                (LABELS[c], step[c], _share(step[c] / total if total else None))
                for c in CATEGORIES
            ],
        )
        stages = data.get("stages") or []
        if len(stages) > 1:
            lines += [
                f"### Pipeline stages (µs {unit}, mean over the stage's GPUs)",
                "",
            ]
            lines += _md_table(
                ["Stage", "Ranks", "Layers", *LAYER_HEADERS[1:]],
                [
                    [
                        f"S{stage['stage']}",
                        ",".join(map(str, stage["ranks"])),
                        f"L{stage['layers'][0]}-L{stage['layers'][1] - 1}",
                        *layer_row("", _scaled(stage["step"], spr))[1:],
                    ]
                    for stage in stages
                ],
            )
        lines += [f"### Per segment (µs {unit}, mean over the GPUs that run it)", ""]
        lines += _md_table(
            LAYER_HEADERS,
            [
                layer_row(label, _scaled(data["mean"][label], spr))
                for label in data["segments"]
            ],
        )
        rows = data.get("collectives") or []
        if rows:
            lines += [f"### Communication (per GPU and {unit.split(' ', 1)[1]})", ""]
            lines += _md_table(
                ["Dim", "Op", "Role", "Count", "Mean µs", "Transfer µs", "Wait µs"],
                [
                    [
                        DIM_LABELS.get(row["dim"], row["dim"]),
                        row["op"],
                        row["role"],
                        f"{row['count_per_step'] * spr:.1f}",
                        row["duration_us_mean"],
                        row["xfer_us_mean"],
                        row["wait_us_mean"],
                    ]
                    for row in rows
                ],
            )
        contention = data.get("contention") or {}
        if contention.get("concurrent_comm_us", 0) > 0:
            lines += _contention_markdown(contention, spr, unit)
        kernels = data.get("kernels") or []
        if kernels:
            lines += [f"### Top kernels (µs per GPU and {unit.split(' ', 1)[1]})", ""]
            lines += _md_table(
                ["Kind", "Kernel", "µs", "Calls"],
                [
                    [
                        row["kind"],
                        f"`{_kernel_name(row['name'], 80)}`",
                        row["us_per_step"] * spr,
                        f"{row['calls_per_step'] * spr:.1f}",
                    ]
                    for row in kernels[:15]
                ],
            )
    lines += ["## Data quality", ""]
    lines += _md_table(["Check", "Value"], _quality_rows(result))
    lines += ["## Method", "", *(f"- {line}" for line in METHOD_LINES), ""]
    return "\n".join(lines)


def _quality_rows(result: dict[str, Any]) -> list[tuple[str, Any]]:
    meta, quality = result["meta"], result["quality"]
    summary = quality.get("decode_summary") or {}
    return [
        ("Parallel layout", meta.get("parallel")),
        (
            "Ranks",
            ", ".join(
                f"{rank} (S{info['stage']})" for rank, info in meta["ranks"].items()
            ),
        ),
        ("Steps matched across ranks", quality["matched_steps"]),
        ("Incomplete steps dropped", quality.get("incomplete_steps", 0)),
        (
            "Decode step: full mean / median / filtered mean",
            (
                " / ".join(
                    _ms(summary[key])
                    for key in ("all_mean_us", "median_us", "filtered_mean_us")
                )
                if summary
                else "n/a"
            ),
        ),
        (
            "Outlier steps dropped",
            ", ".join(
                f"{item['phase']} {_ms(item['wall_us'])}"
                for item in quality.get("outlier_steps") or []
            )
            or 0,
        ),
        ("Clock alignment", quality["alignment"]["method"]),
        (
            "Residual clock offset (max)",
            f"{quality['residual_clock_offset_us_max_abs']:.1f} µs",
        ),
        (
            "TP all-reduces per step (expected)",
            json.dumps(quality.get("expected_markers_per_step")),
        ),
        ("TP all-reduces per step (seen)", json.dumps(quality.get("markers_per_step"))),
        ("Unsegmented rank-steps", quality.get("unsegmented_rank_steps", 0)),
        (
            "Rank-steps with unmatched collectives",
            quality.get("comm_count_mismatch_rank_steps", 0),
        ),
        (
            "Causality violations over tolerance",
            quality.get("causality_violations_over_tolerance", 0),
        ),
        (
            "Pipeline wait carried into later steps",
            _ms(quality.get("pp_wait_carried_us", 0.0)),
        ),
        (
            "Comm on its own stream",
            quality.get("streams", {}).get("comm_on_separate_stream"),
        ),
    ]


def comparison_layer_tables(data: dict[str, Any]) -> list[str]:
    time_rows, share_rows = [], []
    for row in data["layers"]:
        a, b = row["a_metrics"], row["b_metrics"]

        def pick(metrics: dict[str, Any] | None, key: str) -> Any:
            return None if metrics is None else metrics[key]

        stage = f"S{row['stage_a']}/S{row['stage_b']}"
        time_rows.append(
            [
                row["label"],
                stage,
                pick(a, "total_us"),
                pick(b, "total_us"),
                row["change_us"],
                pick(a, "compute_us"),
                pick(b, "compute_us"),
                pick(a, "comm_us"),
                pick(b, "comm_us"),
                pick(a, "overlap_us"),
                pick(b, "overlap_us"),
                pick(a, "exposed_comm_us"),
                pick(b, "exposed_comm_us"),
                row["wall_us"]["a"],
                row["wall_us"]["b"],
            ]
        )
        share_rows.append(
            [
                row["label"],
                *(
                    _share(pick(metrics, key))
                    for key in (
                        "compute_share",
                        "comm_share",
                        "overlap_ratio",
                        "exposed_comm_share",
                    )
                    for metrics in (a, b)
                ),
            ]
        )
    lines = [
        "#### Time per layer (µs per generated token: the layer's share on all GPUs; "
        "Wall = its time on the GPUs of its pipeline stage)",
        "",
    ]
    lines += _md_table(
        [
            "Layer",
            "Stage A/B",
            "A",
            "B",
            "Δ",
            "Compute A",
            "Compute B",
            "Comm A",
            "Comm B",
            "Overlap A",
            "Overlap B",
            "Exposed A",
            "Exposed B",
            "Wall A",
            "Wall B",
        ],
        time_rows,
    )
    lines += ["#### Shares per layer (%)", ""]
    lines += _md_table(
        [
            "Layer",
            "Compute % A",
            "Compute % B",
            "Comm % A",
            "Comm % B",
            "Overlap % A",
            "Overlap % B",
            "Exposed % A",
            "Exposed % B",
        ],
        share_rows,
    )
    return lines


def comparison_title(result: dict[str, Any]) -> str:
    a, b = result["a"], result["b"]
    model = b.get("model") or a.get("model") or "unknown model"
    return f"{a['parallel']} (A) vs {b['parallel']} (B), {model}"


def comparison_appendix(result: dict[str, Any]) -> list[str]:
    """Every number of a comparison as Markdown tables."""
    a, b = result["a"], result["b"]
    same = result["mode"] == "same_gpus"
    lines = ["## Runs", ""]
    bench_keys = (
        ("tpot_ms_mean", "Bench mean TPOT ms"),
        ("ttft_ms_mean", "Bench mean TTFT ms"),
        ("output_tok_s", "Bench output tok/s"),
    )
    slowdown_a, slowdown_b = profiler_slowdown(a), profiler_slowdown(b)
    lines += _md_table(
        ["", "A", "B"],
        [
            ("Run", f"`{a['run']}`", f"`{b['run']}`"),
            ("Parallel layout", a["parallel"], b["parallel"]),
            ("GPUs", a["gpus"], b["gpus"]),
            ("Concurrent sequences", a.get("concurrency"), b.get("concurrency")),
            *(
                (label, a["bench"].get(key), b["bench"].get(key))
                for key, label in bench_keys
            ),
            (
                "Profiled bench output tok/s",
                a["bench_profiled"].get("output_tok_s"),
                b["bench_profiled"].get("output_tok_s"),
            ),
            (
                "Profiler slowdown",
                _pct(slowdown_a) if slowdown_a is not None else None,
                _pct(slowdown_b) if slowdown_b is not None else None,
            ),
        ],
    )
    for phase, data in result["phases"].items():
        change_label = "Δ (B − A)" if same else "B − ideal"
        lines += [f"## Phase `{phase}` (µs per generated token, mean over GPUs)", ""]
        if not same:
            lines += [
                f"B's ideal is A's compute × {result['factor']:.3g} (more GPUs share it), {_transfer_text(data)}, plus A's "
                "waiting, pipeline wait and idle: "
                f"{data['ideal_us']:.1f} µs per token, at best {data['best_speedup']:.2f}x faster than A; "
                f"linear scaling would need {data['linear_us']:.1f} µs.",
                "",
            ]
        lines += _md_table(
            ["", "A", "B", change_label],
            [
                (
                    "Engine steps per token",
                    f"{data['steps_per_round']['a']:.2f}",
                    f"{data['steps_per_round']['b']:.2f}",
                    "",
                ),
                (
                    "Sequences per step",
                    f"{data['sequences_per_step']['a']:.0f}",
                    f"{data['sequences_per_step']['b']:.0f}",
                    "",
                ),
                (
                    "Time per token µs",
                    data["round_us"]["a"],
                    data["round_us"]["b"],
                    data["round_us"]["b"] - data["ideal_us"],
                ),
                *(
                    (
                        LABELS[c],
                        data["round"]["a"][c],
                        data["round"]["b"][c],
                        data["change"][c],
                    )
                    for c in CATEGORIES
                ),
            ],
        )
        ma, mb = data["metrics"]["a"], data["metrics"]["b"]
        lines += ["### Shares", ""]
        lines += _md_table(
            ["Metric", "A", "B"],
            [
                (
                    "Compute share %",
                    _share(ma["compute_share"]),
                    _share(mb["compute_share"]),
                ),
                (
                    "Communication share %",
                    _share(ma["comm_share"]),
                    _share(mb["comm_share"]),
                ),
                (
                    "Communication hidden by compute %",
                    _share(ma["overlap_ratio"]),
                    _share(mb["overlap_ratio"]),
                ),
                (
                    "Communication hidden by compute µs",
                    ma["overlap_us"],
                    mb["overlap_us"],
                ),
                (
                    "Exposed communication share %",
                    _share(ma["exposed_comm_share"]),
                    _share(mb["exposed_comm_share"]),
                ),
                (
                    "Pipeline bubble share %",
                    _share(ma["bubble_share"]),
                    _share(mb["bubble_share"]),
                ),
                ("Idle share %", _share(ma["idle_share"]), _share(mb["idle_share"])),
            ],
        )
        pillars = data["pillars"]
        lines += ["### Time per token by kind (µs per GPU, mean over GPUs)", ""]
        lines += _md_table(
            ["Kind", "A" if same else "Ideal B", "B", change_label],
            [
                [
                    PILLAR_LABELS[name].capitalize(),
                    pillars["ideal"][name],
                    pillars["b"][name],
                    pillars["b"][name] - pillars["ideal"][name],
                ]
                for name, _ in PILLARS
            ],
        )
        work = data["work"]

        def work_row(label: str, pick: Any) -> list[Any]:
            return [label, *(pick(work[side]) for side in ("a", "b"))]

        lines += ["### Work of one GPU per generated token", ""]
        lines += _md_table(
            ["", "A", "B"],
            [
                work_row("Share of each weight matrix", lambda w: f"1/{w['tp']}"),
                work_row("Pipeline stages", lambda w: w["pp"]),
                work_row("Decoder layers per GPU", lambda w: w["layers_per_gpu"]),
                work_row("Engine steps per token", lambda w: w["steps_per_token"]),
                work_row("Sequences per step", lambda w: w["sequences_per_step"]),
                work_row("Decoder weights read %", lambda w: 100 * w["weight_share"]),
                work_row("KV cache read %", lambda w: 100 * w["kv_share"]),
                work_row(
                    "TP all-reduce message KiB (estimate)",
                    lambda w: (
                        w["allreduce_bytes"] / 1024 if w["allreduce_bytes"] else None
                    ),
                ),
            ],
        )
        lines += ["### Per GPU (µs per generated token)", ""]
        lines += _md_table(
            [
                "Run",
                "GPU",
                "Stage",
                "GEMM",
                "Attention",
                "Other compute",
                "Comm transfer",
                "Comm wait",
                "PP transfer",
                "Pipeline wait",
                "Idle",
                "Total",
            ],
            [
                [
                    side.upper(),
                    row["rank"],
                    f"S{row['stage']}",
                    row["values"]["gemm"],
                    row["values"]["attention"],
                    row["values"]["moe"]
                    + row["values"]["linear"]
                    + row["values"]["other"]
                    + row["values"]["memcpy"]
                    + row["values"]["overlap"],
                    row["values"]["comm_xfer"] + row["values"]["comm_unmatched"],
                    row["values"]["comm_wait"],
                    row["values"]["pp_xfer"],
                    row["values"]["bubble"],
                    row["values"]["idle"],
                    sum(row["values"].values()),
                ]
                for side in ("a", "b")
                for row in data["ranks"][side]
            ],
        )
        if any(len(data["stages"][side]) > 1 for side in ("a", "b")):
            lines += [
                "### Pipeline stages (µs per generated token, per GPU of the stage)",
                "",
            ]
            lines += _md_table(
                ["Run", "Stage", "Layers", *LAYER_HEADERS[1:]],
                [
                    [
                        side.upper(),
                        f"S{stage['stage']}",
                        f"L{stage['layers'][0]}-L{stage['layers'][1] - 1}",
                        *layer_row("", stage["round"])[1:],
                    ]
                    for side in ("a", "b")
                    for stage in data["stages"][side]
                ],
            )
        lines += [
            "### Decoder layers vs outside them (µs per generated token, mean over GPUs)",
            "",
        ]
        lines += _md_table(
            ["Part", *(name for name, _ in GROUPS), "Total"],
            [
                [
                    f"{label} {side.upper()}",
                    *_group_values(values[side]).values(),
                    sum(values[side].values()),
                ]
                for label, values in (
                    ("Decoder layers", data["layer_sum"]),
                    ("Outside", data["non_layer"]),
                )
                for side in ("a", "b")
            ],
        )
        lines += ["### Decoder layers", ""]
        lines += comparison_layer_tables(data)
        lines += [
            "### Outside decoder layers (µs per generated token, mean over GPUs)",
            "",
        ]
        lines += _md_table(
            LAYER_HEADERS,
            [
                layer_row("A pre/post", data["non_layer"]["a"]),
                layer_row("B pre/post", data["non_layer"]["b"]),
            ],
        )
        rows = data.get("collectives") or []
        if rows:
            lines += ["### Communication (per generated token, mean over GPUs)", ""]

            def side(stats: dict[str, Any] | None, key: str) -> Any:
                return None if stats is None else stats[key]

            lines += _md_table(
                [
                    "Dim",
                    "Op",
                    "Role",
                    "Count A",
                    "Count B",
                    "Mean µs A",
                    "Mean µs B",
                    "Transfer µs A",
                    "Transfer µs B",
                    "Wait µs A",
                    "Wait µs B",
                    "Total µs A",
                    "Total µs B",
                ],
                [
                    [
                        DIM_LABELS.get(row["dim"], row["dim"]),
                        row["op"],
                        row["role"],
                        *(
                            (
                                side(row[s], key)
                                if key != "count" or row[s] is None
                                else f"{row[s]['count']:.1f}"
                            )
                            for key in (
                                "count",
                                "duration_us",
                                "xfer_us",
                                "wait_us",
                                "total_us",
                            )
                            for s in ("a", "b")
                        ),
                    ]
                    for row in rows
                ],
            )
        kernels = data.get("kernels") or []
        if kernels:
            lines += [
                "### Kernels with the largest change (µs per generated token, mean over GPUs)",
                "",
            ]
            lines += _md_table(
                [
                    "Kind",
                    "Kernel",
                    "A µs",
                    "B µs",
                    change_label,
                    "A calls",
                    "B calls",
                    "Status",
                ],
                [
                    [
                        row["kind"],
                        f"`{_kernel_name(row['name'], 80)}`",
                        row["a_us"],
                        row["b_us"],
                        row["change_us"],
                        f"{row['a_calls']:.1f}",
                        f"{row['b_calls']:.1f}",
                        row["status"],
                    ]
                    for row in kernels[:20]
                ],
            )
    lines += ["## Method", "", *(f"- {line}" for line in METHOD_LINES), ""]
    return lines


def render_compare_markdown(result: dict[str, Any]) -> str:
    lines = [f"# {comparison_title(result)}", "", "## Findings", ""]
    lines += [f"- {item['text']}" for item in compare_findings(result)]
    lines += gap.markdown(result.get("gap"))
    for phase, data in result["phases"].items():
        if wf := data.get("waterfall"):
            lines.extend(
                [
                    "",
                    f"### {phase} observed B minus A ({wf['delta']:+.3f} us per GPU)",
                    "",
                ]
            )
            lines.extend(
                f"- {row['key']} {row['delta']:+.3f} us"
                for row in wf["items"]
                if row["delta"]
            )
            lines.append(f"- Rounding residual {wf['residual']:+.3f} us")
        for side, timeline in data.get("timeline", {}).items():
            for path_line in critical.report(timeline):
                lines.append(f"- {side.upper()} {path_line}")
        for side, scan in data.get("diagnostics", {}).items():
            if scan.get("items") or diagnostics.impact_brief(scan):
                lines += [
                    "",
                    f"### {side.upper()} {phase} screening signals (not additive savings)",
                    "",
                ]
                lines.extend(
                    "- " + item
                    for item in diagnostics.impact_brief(scan) + diagnostics.brief(scan)
                )
    lines += ["", *comparison_appendix(result)]
    return "\n".join(lines)


def _inline_html(text: str) -> str:
    text = html_escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?!\w)", r"<em>\1</em>", text)
    return re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        r'<a href="\2" rel="noopener noreferrer">\1</a>',
        text,
    )


def html_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


_HTML_STYLE = """
body{font:14px/1.55 system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;color:#18181b;background:#f6f6f7;margin:0}
main{max-width:1180px;margin:24px auto;padding:28px 32px;background:#fff;border:1px solid #e5e5e8;border-radius:8px}
h1{font-size:22px;margin:0 0 12px}h2{font-size:18px;margin:28px 0 10px;padding-top:8px;border-top:1px solid #e5e5e8}
h3{font-size:15px;margin:20px 0 8px}h4{font-size:13px;margin:16px 0 6px;color:#52525b}
table{border-collapse:collapse;margin:6px 0 14px;font-size:12px;font-variant-numeric:tabular-nums;display:block;overflow-x:auto}
th,td{border-bottom:1px solid #e5e5e8;padding:4px 10px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{background:#fafafa;color:#52525b;font-weight:600}
code{font:12px ui-monospace,Menlo,Consolas,monospace;background:#f3f3f5;border:1px solid #e5e5e8;border-radius:4px;padding:0 4px}
blockquote{margin:0 0 14px;padding:6px 12px;border-left:3px solid #d4d4d8;color:#52525b;font-size:12px}
pre{background:#f8f8f9;border:1px solid #e5e5e8;border-radius:6px;padding:10px 12px;overflow:auto}pre code{border:0;background:none;padding:0}
"""


def markdown_to_html(markdown: str, title: str) -> str:
    """Self-contained HTML of the Markdown subset used by the reports."""
    out: list[str] = []
    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if stripped.startswith("```"):
            block = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index])
                index += 1
            out.append(f"<pre><code>{html_escape(chr(10).join(block))}</code></pre>")
            index += 1
            continue
        heading = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            out.append(f"<h{level}>{_inline_html(heading.group(2))}</h{level}>")
            index += 1
            continue
        if stripped.startswith(">"):
            quote = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote.append(lines[index].strip()[1:].strip())
                index += 1
            out.append(f"<blockquote>{_inline_html(' '.join(quote))}</blockquote>")
            continue
        if stripped.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = [
                    cell.strip().replace("\\|", "|")
                    for cell in re.split(r"(?<!\\)\|", lines[index].strip())[1:-1]
                ]
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    rows.append(cells)
                index += 1
            if rows:
                head = "".join(f"<th>{_inline_html(cell)}</th>" for cell in rows[0])
                body = "".join(
                    "<tr>"
                    + "".join(f"<td>{_inline_html(cell)}</td>" for cell in row)
                    + "</tr>"
                    for row in rows[1:]
                )
                out.append(
                    f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
                )
            continue
        bullet = re.match(r"^(?:[-*]|\d+\.)\s+(.*)$", stripped)
        if bullet:
            ordered = stripped[0].isdigit()
            items = []
            while index < len(lines):
                match = re.match(r"^(?:[-*]|\d+\.)\s+(.*)$", lines[index].strip())
                if not match:
                    break
                items.append(f"<li>{_inline_html(match.group(1))}</li>")
                index += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue
        if stripped:
            paragraph = [stripped]
            index += 1
            while (
                index < len(lines)
                and lines[index].strip()
                and not re.match(
                    r"^(#{1,4}\s|\||```|>|[-*]\s|\d+\.\s)", lines[index].strip()
                )
            ):
                paragraph.append(lines[index].strip())
                index += 1
            out.append(f"<p>{_inline_html(' '.join(paragraph))}</p>")
            continue
        index += 1
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{html_escape(title)}</title>"
        f"<style>{_HTML_STYLE}</style></head><body><main>{''.join(out)}</main></body></html>"
    )


def write_analysis(result: dict[str, Any], out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "attribution.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    csv_path = out_dir / "attribution_layers.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["phase", "segment", "stage", "rank", *CATEGORIES, "total_us"])
        for phase, data in result["phases"].items():
            for label in [*data["segments"], STEP_KEY]:
                rows = [("mean", data["mean"][label]), *data["per_rank"][label].items()]
                for rank, values in rows:
                    writer.writerow(
                        [phase, label, data["segment_stage"].get(label, ""), rank]
                        + [round(values[category], 3) for category in CATEGORIES]
                        + [round(sum(values.values()), 3)]
                    )
    markdown = render_analysis_markdown(result)
    markdown_path = out_dir / "attribution_report.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    html_path = out_dir / "attribution.html"
    html_path.write_text(
        markdown_to_html(markdown, "Compute vs communication"), encoding="utf-8"
    )
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "html": str(html_path),
        "markdown": str(markdown_path),
    }


def write_comparison_csv(result: dict[str, Any], path: Path) -> None:
    keys = (
        "total_us",
        "compute_us",
        "comm_us",
        "compute_share",
        "comm_share",
        "overlap_ratio",
        "overlap_us",
        "exposed_comm_us",
        "exposed_comm_share",
        "bubble_us",
        "idle_us",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "phase",
                "layer",
                "stage_a",
                "stage_b",
                *(f"{key}_{side}" for key in keys for side in ("a", "b")),
                "change_us",
                "wall_us_a",
                "wall_us_b",
            ]
        )
        for phase, data in result["phases"].items():
            for row in data["layers"]:
                values = []
                for key in keys:
                    for side in ("a_metrics", "b_metrics"):
                        value = row[side][key] if row[side] else None
                        values.append("" if value is None else round(value, 4))
                writer.writerow(
                    [
                        phase,
                        row["label"],
                        row["stage_a"],
                        row["stage_b"],
                        *values,
                        "" if row["change_us"] is None else round(row["change_us"], 3),
                        *(
                            (
                                ""
                                if row["wall_us"][side] is None
                                else round(row["wall_us"][side], 3)
                            )
                            for side in ("a", "b")
                        ),
                    ]
                )


def write_compare(
    result: dict[str, Any], out_dir: Path, stem: str = "compare"
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    csv_path = out_dir / f"{stem}_layers.csv"
    write_comparison_csv(result, csv_path)
    markdown = render_compare_markdown(result)
    markdown_path = out_dir / f"{stem}.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    html_path = out_dir / f"{stem}.html"
    html_path.write_text(
        markdown_to_html(markdown, comparison_title(result)), encoding="utf-8"
    )
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "html": str(html_path),
        "markdown": str(markdown_path),
    }


def _rounded(value: Any, digits: int = 1) -> Any:
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {key: _rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item, digits) for item in value]
    return value


def _layer_matrix(
    segments: Sequence[str], mean: dict[str, Any], spr: float
) -> dict[str, Any]:
    return {
        "columns": LAYER_HEADERS,
        "rows": [
            _rounded(layer_row(label, _scaled(mean[label], spr))) for label in segments
        ],
    }


def _contention_summary(contention: dict[str, Any], spr: float) -> dict[str, Any]:
    return _rounded(
        {
            "concurrent_comm_us": contention["concurrent_comm_us"] * spr,
            "comm_busy_us": contention["comm_busy_us"] * spr,
            "concurrent_comm_share": contention["concurrent_comm_share"],
            "share_of_comm_busy": contention["share_of_comm_busy"],
            "pairs": [
                {
                    "pair": row["pair"],
                    "us_per_step": row["us_per_step"] * spr,
                    "share_of_step": row["share_of_step"],
                }
                for row in contention["pairs"]
            ],
            "ops": contention["ops"],
        },
        4,
    )


def agent_summary(
    result: dict[str, Any], include_layers: bool = True
) -> dict[str, Any]:
    """Compact, rounded view of one run for an LLM."""
    quality, meta = result["quality"], result["meta"]
    phases: dict[str, Any] = {}
    for phase, data in result["phases"].items():
        spr = steps_per_round(result, phase)
        step = _scaled(data["mean"][STEP_KEY], spr)
        entry: dict[str, Any] = {
            "unit": (
                "µs per generated token per GPU" if spr != 1 else "µs per step per GPU"
            ),
            "steps": data["steps"],
            "sequences_per_step": data["sequences_per_step"],
            "steps_per_round": spr,
            "screening": diagnostics.shortlist(data.get("diagnostics", {})),
            "barrier_impact": diagnostics.impact_brief(data.get("diagnostics", {})),
            "critical_path": critical.brief(data.get("token_timeline")),
            "breakdown_us": _rounded(step),
            "metrics": _rounded(derived_metrics(step), 4),
            "stages": [
                {
                    "stage": stage["stage"],
                    "ranks": stage["ranks"],
                    "layers": stage["layers"],
                    "metrics": _rounded(
                        derived_metrics(_scaled(stage["step"], spr)), 3
                    ),
                }
                for stage in data.get("stages", [])
            ],
            "collectives": _rounded(data.get("collectives", [])),
        }
        contention = data.get("contention")
        if contention:
            entry["contention"] = _contention_summary(contention, spr)
        if include_layers:
            entry["layers"] = _layer_matrix(data["segments"], data["mean"], spr)
        phases[phase] = entry
    return {
        "model": meta.get("model"),
        "parallel": meta.get("parallel"),
        "topology": meta.get("topology"),
        "world_size": meta["world_size"],
        "layout": meta["layout"],
        "concurrency": meta.get("concurrency"),
        "bench": meta.get("bench"),
        "bench_profiled": meta.get("bench_profiled"),
        "timing_source": meta.get("timing_source", "unknown"),
        "quality": {
            key: quality.get(key, 0)
            for key in (
                "matched_steps",
                "incomplete_steps",
                "outlier_steps",
                "decode_summary",
                "expected_markers_per_step",
                "markers_per_step",
                "residual_clock_offset_us_max_abs",
                "causality_violations_over_tolerance",
                "comm_count_mismatch_rank_steps",
                "unsegmented_rank_steps",
                "pp_wait_carried_us",
            )
        }
        | {"alignment": quality["alignment"]["method"]},
        "findings": analysis_findings(result),
        "phases": phases,
    }


def compare_summary(
    result: dict[str, Any], include_layers: bool = True, include_timeline: bool = False
) -> dict[str, Any]:
    """Compact, rounded view of a comparison for an LLM and the UI."""
    phases: dict[str, Any] = {}
    for phase, data in result["phases"].items():
        entry = {
            key: _rounded(data[key], 3)
            for key in (
                "unit",
                "steps_per_round",
                "sequences_per_step",
                "steps",
                "round_us",
                "speedup",
                "ideal_speedup",
                "comm_scale",
                "comm_source",
                "scaling_efficiency",
                "linear_us",
                "ideal_us",
                "best_speedup",
                "round_delta_se_us",
            )
        }
        entry["round"] = _rounded(data["round"])
        entry["change"] = _rounded(data["change"])
        entry["waterfall"] = data.get("waterfall")
        entry["critical_path"] = {
            s: critical.brief(t) for s, t in data.get("timeline", {}).items()
        }
        entry["groups"] = {
            side: _rounded(_group_values(data["round"][side])) for side in ("a", "b")
        } | {"change": _rounded(_group_values(data["change"]))}
        entry["metrics"] = _rounded(data["metrics"], 4)
        for key in ("non_layer", "layer_sum"):
            values = data[key]
            entry[key] = _rounded(
                {side: derived_metrics(values[side]) for side in ("a", "b")}
                | {
                    "ideal": derived_metrics(
                        ideal_values(values["a"], result["factor"], data["comm_scale"])
                    )
                }
            )
        entry["parts"] = {
            "layers": _rounded(data["layer_sum"]),
            "outside": _rounded(data["non_layer"]),
        }
        entry["pillars"] = _rounded(data["pillars"])
        entry["work"] = _rounded(data["work"], 4)
        entry["ranks"] = {
            side: [{**row, "values": _rounded(row["values"])} for row in rows]
            for side, rows in data["ranks"].items()
        }
        if include_timeline:
            entry["timeline"] = data["timeline"]
            entry["diagnostics"] = data.get("diagnostics", {})
        else:
            entry["barrier_impact"] = {
                side: diagnostics.impact_brief(scan)
                for side, scan in data.get("diagnostics", {}).items()
            }
            entry["screening"] = {
                side: diagnostics.shortlist(scan)
                for side, scan in data.get("diagnostics", {}).items()
            }
        entry["stages"] = {
            side: [
                {
                    "stage": stage["stage"],
                    "ranks": stage["ranks"],
                    "layers": stage["layers"],
                    "round": _rounded(stage["round"]),
                    "metrics": _rounded(stage["metrics"], 4),
                }
                for stage in stages
            ]
            for side, stages in data["stages"].items()
        }
        entry["collectives"] = _rounded(data["collectives"])
        entry["kernels"] = [
            _rounded({**row, "name": _kernel_name(row["name"], 90)})
            for row in data["kernels"][:12]
        ]
        if include_layers:
            entry["layers"] = [
                {
                    "label": row["label"],
                    "stage_a": row["stage_a"],
                    "stage_b": row["stage_b"],
                    "a": _rounded(row["a_metrics"], 4),
                    "b": _rounded(row["b_metrics"], 4),
                    "wall_us": _rounded(row["wall_us"]),
                    "change_us": _rounded(row["change_us"]),
                }
                for row in data["layers"]
            ]
        phases[phase] = entry
    return {
        "mode": result["mode"],
        "change_definition": (
            "B - A"
            if result["mode"] == "same_gpus"
            else f"B - ideal (A's compute x {result['factor']:.4g}; transfers x comm_scale; "
            "waiting, pipeline wait and idle as in A)"
        ),
        "factor": result["factor"],
        "a": result["a"],
        "b": result["b"],
        "findings": compare_findings(result),
        "paired_throughput": result.get("paired_throughput"),
        "gap": _rounded(result.get("gap"), 4),
        "phases": phases,
    }


def brief(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "parallel": result["meta"].get("parallel"),
        "world_size": result["meta"]["world_size"],
        "alignment": result["quality"]["alignment"]["method"],
        "phases": {
            phase: {
                "steps": data["steps"],
                "segments": len(data["segments"]),
                **_rounded(
                    derived_metrics(
                        _scaled(data["mean"][STEP_KEY], steps_per_round(result, phase))
                    ),
                    4,
                ),
            }
            for phase, data in result["phases"].items()
        },
    }


def analyze_run(
    trace_dir: Path,
    *,
    num_layers: int | None = None,
    tp: int | None = None,
    pp: int | None = None,
    comms_per_layer: int = 2,
    pre_comms: int = 1,
    violation_tolerance_us: float = 1.0,
    out: Path | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Analyze one run and keep the same measurement metadata in both CLIs."""
    profile_dir = trace_dir
    if (profile_dir / "vllm-profile").is_dir():
        profile_dir = profile_dir / "vllm-profile"
    files, timeline = select_trace_files(profile_dir)
    if not files:
        raise ValueError(f"No PyTorch trace files under {trace_dir}")
    info = run_model_info(profile_dir.resolve().parent)
    num_layers = num_layers or info["num_layers"]
    if not num_layers:
        raise ValueError(
            "--num-layers is required: the run's model config could not be read"
        )
    topology = Topology(**info["topology"]) if info["topology"] else None
    if tp or pp:
        topology = topology or Topology()
        topology = Topology(
            tp or topology.tp, pp or topology.pp, topology.dp, topology.ep
        )
    layout = Layout(num_layers, comms_per_layer, pre_comms)
    facts = run_facts.read(profile_dir.resolve().parent)
    result = analyze(
        files, layout, topology, violation_tolerance_us, facts.get("exchange")
    )
    result["meta"].update(
        trace_dir=str(profile_dir),
        timeline=timeline,
        model=info["model"],
        concurrency=info["concurrency"],
        bench=info["bench"],
        bench_profiled=info["bench_profiled"],
        mixed_request_rate=info.get("mixed_request_rate"),
        timing_source=info["timing_source"],
        measurement_id=info["measurement_id"],
        workload=info["workload"],
        deployment=info["deployment"],
        model_shape=info["model_shape"],
        facts=facts,
    )
    outputs = write_analysis(result, out or profile_dir / "attribution")
    return result, outputs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vap attribute",
        description="Per-layer compute vs communication attribution of vLLM rank traces.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze_parser = subparsers.add_parser("analyze", help="Attribute one run")
    analyze_parser.add_argument(
        "trace_dir", type=Path, help="Run directory or its vllm-profile directory"
    )
    analyze_parser.add_argument(
        "--num-layers",
        type=int,
        help="Decoder layers (default: the run's model config)",
    )
    analyze_parser.add_argument(
        "--tp", type=int, help="Tensor parallel size (default: the run's config)"
    )
    analyze_parser.add_argument(
        "--pp", type=int, help="Pipeline parallel size (default: the run's config)"
    )
    analyze_parser.add_argument("--comms-per-layer", type=int, default=2)
    analyze_parser.add_argument("--pre-comms", type=int, default=1)
    analyze_parser.add_argument("--violation-tolerance-us", type=float, default=1.0)
    analyze_parser.add_argument("--out", type=Path)
    compare_parser = subparsers.add_parser("compare", help="Compare two analyzed runs")
    compare_parser.add_argument("base", type=Path, help="attribution.json of run A")
    compare_parser.add_argument("target", type=Path, help="attribution.json of run B")
    compare_parser.add_argument(
        "--pair",
        nargs=2,
        type=Path,
        action="append",
        default=[],
        metavar=("A", "B"),
        help="Additional independent, interleaved A/B attribution JSON files; repeat for each pair",
    )
    compare_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "analyze":
        try:
            result, outputs = analyze_run(
                args.trace_dir,
                num_layers=args.num_layers,
                tp=args.tp,
                pp=args.pp,
                comms_per_layer=args.comms_per_layer,
                pre_comms=args.pre_comms,
                violation_tolerance_us=args.violation_tolerance_us,
                out=args.out,
            )
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps({"outputs": outputs, "summary": brief(result)}, indent=2))
    else:
        base = json.loads(args.base.read_text(encoding="utf-8"))
        target = json.loads(args.target.read_text(encoding="utf-8"))
        result = compare(base, target)
        if args.pair:
            pairs = [(result["a"], result["b"])]
            for left, right in args.pair:
                pairs.append(
                    (
                        run_header(json.loads(left.read_text(encoding="utf-8"))),
                        run_header(json.loads(right.read_text(encoding="utf-8"))),
                    )
                )
            try:
                result["paired_throughput"] = paired_throughput(pairs)
            except ValueError as error:
                parser.error(str(error))
        outputs = write_compare(result, args.out)
        print(
            json.dumps(
                {"outputs": outputs, "findings": compare_findings(result)},
                indent=2,
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
