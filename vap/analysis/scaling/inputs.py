"""Offline readers for portable run manifests and legacy VAP TP scans."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from vap.config import PARALLEL_SIZE_ALIASES, parallel_sizes

TIMED = "Timed benchmark finished (profiler off)"
SAMPLE = re.compile(
    r"(\d\d-\d\d \d\d:\d\d:\d\d).*?Running: \d+ reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%"
)


@dataclass(frozen=True)
class Source:
    name: str
    repeat: str
    directory: Path
    config: Path
    bench: Path
    attribution: Path | None
    hardware: str
    revision: str
    role: str = "timed"
    rc: str = "0"
    expected: tuple[int, int] | None = None


@dataclass
class Measurement:
    source: Source
    label: dict
    signature: str
    tp: int
    warnings: list[str] = field(default_factory=list)
    pairs: list[tuple[float, float]] = field(default_factory=list)
    seconds: float = 0
    output_tps: float = 0
    kv: int | None = None
    pressure: int = 0
    samples: int = 0
    identity: tuple = ()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(data, dict), f"Expected an object in {path.name}")
    return data


def sources(manifest: Path, hardware: str | None, logs: Path | None) -> list[Source]:
    root = manifest.parent
    entries = []
    if manifest.suffix.lower() == ".tsv":
        require(hardware, "Provide --hardware for a legacy sweep")
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                name = row["name"]
                match = re.fullmatch(r"([\w.-]+)_(p[1-9]\d*|d)_tp(\d+)_c(\d+)", name)
                require(match, f"Unrecognized sweep row {name!r}")
                _, arm, tp, c = match.groups()
                original = root / row["bench_json"]
                archive = root / "tp_bench" / f"{name}.json"
                directory = logs / name if logs else original.parent
                if logs and not directory.is_dir():
                    directory = logs / row["log_dir"]
                entries.append(
                    Source(
                        name,
                        arm,
                        directory,
                        root / "tp_vap_configs" / f"{name}.json",
                        archive if archive.is_file() else original,
                        (
                            root / "tp_attr" / name / "attribution.json"
                            if arm == "d"
                            else None
                        ),
                        hardware,
                        "legacy",
                        "trace" if arm == "d" else "timed",
                        row["rc"],
                        (int(tp), int(c)),
                    )
                )
    else:
        data = read_json(manifest)
        require(
            data.get("schema_version") == 1 and isinstance(data.get("runs"), list),
            "Expected schema_version 1 and runs[]",
        )
        for row in data["runs"]:
            d = root / row["dir"]
            role = row.get("role", "timed")
            require(role in ("timed", "trace"), "Unknown role")
            machine = row.get("hardware") or data.get("hardware") or hardware
            require(
                isinstance(machine, str) and machine.strip(),
                "Missing hardware baseline",
            )
            trace = (
                root / row["attribution"]
                if row.get("attribution")
                else d / "vllm-profile/attribution/attribution.json"
            )
            entries.append(
                Source(
                    row["id"],
                    str(row["repeat"]) if role == "timed" else "trace",
                    d,
                    root / row["config"] if row.get("config") else d / "config.json",
                    root / row["bench"] if row.get("bench") else d / "vllm_bench.json",
                    trace if role == "trace" or row.get("attribution") else None,
                    machine,
                    row.get("revision", data.get("revision", "unspecified")),
                    role,
                )
            )
    require(entries, "No runs in manifest")
    require(
        all(
            isinstance(e.name, str) and e.name.strip() and e.repeat.strip()
            for e in entries
        ),
        "Missing run ID or repeat",
    )
    require(len({e.name for e in entries}) == len(entries), "Duplicate run IDs")
    return entries


def positive(value):
    require(
        not isinstance(value, bool) and str(value).isdigit() and int(value) > 0,
        "Expected a positive integer",
    )
    return int(value)


def describe(source: Source) -> Measurement:
    cfg = read_json(source.config)
    deploy = dict(cfg["vllm_deploy_cfg"])
    workload = cfg["vllm_bench_cfg"]
    container = cfg["container_cfg"]
    for aliases in PARALLEL_SIZE_ALIASES.values():
        sizes = [positive(deploy[k]) for k in aliases if k in deploy]
        require(len(sizes) <= 1, "Conflicting parallelism aliases")
    tp, pp, dp, ep = parallel_sizes(deploy)
    require(
        pp == dp == ep == 1 and not cfg.get("distributed_cfg", {}).get("enable"),
        "Only single-node pure TP is supported",
    )
    for key in PARALLEL_SIZE_ALIASES["tensor"]:
        deploy.pop(key, None)
    c = positive(workload["--max-concurrency"])
    require(
        not source.expected or source.expected == (tp, c),
        "TSV and config disagree on TP or concurrency",
    )
    require("--profile" not in workload, "Profiled benchmark cannot provide timing")
    require(
        workload.get("--dataset-name") == "random",
        "Only fixed-length random workloads are supported",
    )
    label = dict(
        model=cfg["model_cfg"]["model_name"],
        revision=source.revision,
        hardware=source.hardware,
        concurrency=c,
        input_tokens=positive(workload["--random-input-len"]),
        output_tokens=positive(workload["--random-output-len"]),
        requests=positive(workload["--num-prompts"]),
        dtype=deploy.get("--dtype", "auto"),
        rate=workload.get("--request-rate", "default"),
    )
    require(
        isinstance(label["model"], str)
        and label["model"]
        and container.get("image_name")
        and container.get("image_tag"),
        "Missing model or image identity",
    )
    # Compare the full configuration privately. Never serialize environment variables or paths.
    key = json.dumps(
        [
            label,
            cfg["model_cfg"],
            workload,
            deploy,
            {k: v for k, v in container.items() if k != "devices"},
        ],
        sort_keys=True,
        allow_nan=False,
    )
    return Measurement(source, label, key, tp)


def optional_text(path):
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def check_timing(m: Measurement):
    src = m.source
    vap = optional_text(src.directory / "vap_log.txt")
    require(TIMED in vap, "Missing profiler-off timing marker")
    status = src.directory / "run_status.json"
    if status.exists():
        finished = read_json(status)
        require(
            finished.get("status") == "completed" and finished.get("exit_code", 0) == 0,
            "Run did not complete",
        )
    if src.rc != "0":
        post = vap.split(TIMED, 1)[1]
        require(
            src.rc in ("130", "orphan")
            and "Profiled benchmark finished" in post
            and (
                "TensorBoard started" in post
                or "Perfetto Trace Processor started" in post
            ),
            "Interrupted run without post-processing evidence",
        )
        m.warnings.append(
            f"Legacy exit {src.rc} after benchmark completion and viewer startup"
        )


def read_timing(m: Measurement):
    check_timing(m)
    b = read_json(m.source.bench)
    n = m.label["requests"]
    require(
        b["completed"] == b["num_prompts"] == n and b["failed"] == 0,
        "Failed or missing requests",
    )
    require(isinstance(b.get("date"), str) and b["date"], "Missing measurement date")
    require(b["max_concurrency"] == m.label["concurrency"], "Unexpected concurrency")
    if b.get("model_id"):
        require(
            b["model_id"].rstrip("/").endswith("/" + m.label["model"])
            or b["model_id"] == m.label["model"],
            "Benchmark model mismatch",
        )
    for key, label in (
        ("input_lens", "input_tokens"),
        ("output_lens", "output_tokens"),
    ):
        require(
            len(b[key]) == n and set(b[key]) == {m.label[label]},
            "Token lengths differ from config",
        )
    require(
        b["total_output_tokens"] == sum(b["output_lens"]), "Output token total mismatch"
    )
    m.seconds = float(b["duration"])
    m.output_tps = float(b["output_throughput"])
    require(
        math.isfinite(m.seconds)
        and m.seconds > 0
        and math.isfinite(m.output_tps)
        and math.isclose(
            m.output_tps, b["total_output_tokens"] / m.seconds, abs_tol=0.001
        ),
        "Invalid duration or throughput",
    )
    m.identity = (b["date"], m.seconds, m.output_tps)
    if m.label["output_tokens"] < 2 or not b.get("ttfts") or not b.get("latencies"):
        m.warnings.append(
            "Joint latency unavailable: need request pairs and at least two output tokens"
        )
    else:
        require(
            len(b["ttfts"]) == len(b["latencies"]) == n,
            "Latency arrays do not match request count",
        )
        for f, lat in zip(b["ttfts"], b["latencies"]):
            require(
                math.isfinite(f) and math.isfinite(lat) and 0 <= f <= lat,
                "Invalid request latency",
            )
            m.pairs.append((f, 1000 * (lat - f) / (m.label["output_tokens"] - 1)))


def read_samples(m: Measurement):
    log = optional_text(m.source.directory / "vllm_deploy.log")
    match = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
    if match:
        m.kv = int(match[1].replace(",", ""))
    end = datetime.strptime(m.identity[0], "%Y%m%d-%H%M%S")
    for stamp, w, u in SAMPLE.findall(log):
        when = datetime.strptime(f"{end.year}-{stamp}", "%Y-%m-%d %H:%M:%S")
        if when > end and when.month == 12 and end.month == 1:
            when = when.replace(year=end.year - 1)
        if 0 <= (end - when).total_seconds() < m.seconds:
            m.samples += 1
            m.pressure += int(int(w) > 0 and float(u) >= 90)
    if not m.samples:
        m.warnings.append("No server samples in timed window")
