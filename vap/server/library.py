"""Authenticated imports and analysis of local experiment artifacts."""

import gzip
import json
import math
import re
import secrets
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs

from vap.analysis import attribution as ta
from vap.analysis.scaling.analysis import analyze
from vap.analysis.scaling.inputs import Source
from vap.analysis.trace_identity import trace_signature, trace_version
from vap.server import settings

MAX_IMPORT = 2 * 1024**3
MAX_REPORT = 32 * 1024**2
MARK = "trace-import.json"


def import_info(directory):
    path = directory / MARK
    if not path.is_file() or path.is_symlink():
        return None
    try:
        meta = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    if (
        isinstance(meta, dict)
        and isinstance(meta.get("annotated"), bool)
        and isinstance(meta.get("name"), str)
        and isinstance(meta.get("layers"), int)
    ):
        return meta
    return None


def reports():
    folder = settings.LOGS_DIR.parent / "reports"
    if not folder.is_dir() or folder.is_symlink():
        return []
    return sorted(
        p.name
        for p in folder.glob("*.json")
        if p.is_file() and not p.is_symlink() and p.stat().st_size <= MAX_REPORT
    )


def read_report(name):
    if name not in reports():
        raise ValueError("报告不存在或超过 32 MiB")
    return json.loads(
        (settings.LOGS_DIR.parent / "reports" / name).read_text(encoding="utf-8-sig")
    )


def from_measurements(data):
    items = data.get("runs")
    hardware = data.get("hardware")
    if not isinstance(hardware, str) or not hardware.strip() or len(hardware) > 100:
        raise ValueError("需要同一硬件环境标识")
    if not isinstance(items, list) or not 1 <= len(items) <= 50:
        raise ValueError("选择 1 到 50 次实测运行")
    entries = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("运行参数无效")
        name, repeat = item.get("run"), item.get("repeat")
        if (
            not isinstance(name, str)
            or name in ("", ".", "..")
            or Path(name).name != name
            or name in seen
            or not isinstance(repeat, str)
            or not re.fullmatch(r"[\w.-]{1,40}", repeat)
        ):
            raise ValueError("运行不可重复，轮次应为简短标识")
        seen.add(name)
        d = settings.LOGS_DIR / name
        if (
            not d.is_dir()
            or d.is_symlink()
            or (d / MARK).exists()
            or any(
                (d / f).is_symlink()
                for f in (
                    "config.json",
                    "vllm_bench.json",
                    "vap_log.txt",
                    "run_status.json",
                    "vllm_deploy.log",
                )
            )
        ):
            raise ValueError("需要本机无采集计时记录")
        entries.append(
            Source(
                name,
                repeat,
                d,
                d / "config.json",
                d / "vllm_bench.json",
                None,
                hardware.strip(),
                "local",
            )
        )
    result = analyze(entries, None, include_latencies=True)
    if not result["groups"]:
        reasons = [f"{i['id']} · {i['reason']}" for i in result["issues"][:3]]
        raise ValueError("未找到有效的无采集计时。" + " / ".join(reasons))
    return result


def _copy(src, dest, limit, exact=False):
    total = 0
    with dest.open("xb") as out:
        while not exact or total < limit:
            block = src.read(min(1024**2, limit - total + (0 if exact else 1)))
            if not block:
                break
            total += len(block)
            if total > limit:
                raise ValueError("解压后的 Trace 超过上限")
            out.write(block)
    if total == 0 or (exact and total != limit):
        raise ValueError("上传不完整")
    return total


def upload(stream, length, query):
    """Accept raw Trace files or VAP ZIPs. Never extract client paths or configs."""
    if not 0 < length <= MAX_IMPORT:
        raise ValueError("Trace 上限为 2 GiB")
    fields = parse_qs(query)
    name = fields.get("name", [""])[0]
    depth = int(fields.get("layers", ["0"])[0])
    if len(name) > 255 or not 0 <= depth <= 1024:
        raise ValueError("文件名或层数无效")
    run_id = (
        "import_"
        + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_")
        + secrets.token_hex(4)
    )
    logs = settings.LOGS_DIR
    logs.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=logs.parent) as folder:
        root = Path(folder)
        source = root / "upload"
        _copy(stream, source, length, True)
        run = root / "run"
        profile = run / "vllm-profile"
        profile.mkdir(parents=True)
        remaining = MAX_IMPORT
        ranks = set()
        annotated = True

        def ingest(file, filename):
            nonlocal remaining, annotated
            if len(ranks) >= 128:
                raise ValueError("最多支持 128 个 Rank")
            raw = root / "rank.pt.trace.json"
            if filename.endswith(".gz"):
                with gzip.GzipFile(fileobj=file) as uncompressed:
                    remaining -= _copy(uncompressed, raw, remaining)
            else:
                remaining -= _copy(file, raw, remaining)
            hinted = ta.rank_from_name(Path(filename).name)
            parsed = ta.read_rank_trace(raw, -1 if hinted is None else hinted)
            rank = parsed.rank
            if rank == -1 and not ranks:
                rank = 0
            if (
                not 0 <= rank < 2**31
                or rank in ranks
                or (hinted is not None and rank != hinted)
            ):
                raise ValueError(
                    "Rank 重复、缺失或与文件名不符，请仅选择一次运行的原始文件"
                )
            if not parsed.kernels or any(
                not math.isfinite(k.start) or not math.isfinite(k.end)
                for k in parsed.kernels
            ):
                raise ValueError("缺少可用的 GPU 事件")
            annotated = annotated and bool(parsed.steps)
            ranks.add(rank)
            raw.rename(profile / f"rank{rank}.pt.trace.json")

        try:
            if name.lower().endswith(".zip"):
                with zipfile.ZipFile(source) as z:
                    for item in z.infolist():
                        path = Path(item.filename)
                        if (
                            item.is_dir()
                            or "aligned" in path.parts
                            or "merged_trace" in path.name
                            or not path.name.endswith((".trace.json", ".trace.json.gz"))
                        ):
                            continue
                        if item.file_size > MAX_IMPORT or item.flag_bits & 1:
                            raise ValueError("文件过大或已加密")
                        with z.open(item) as member:
                            ingest(member, path.name)
            elif name.endswith((".json", ".json.gz")):
                with source.open("rb") as f:
                    ingest(f, name)
            if not ranks:
                raise ValueError(
                    "请选择 PyTorch Trace 或包含每个 Rank 的 .trace.json 文件的 ZIP"
                )
        except (
            gzip.BadGzipFile,
            zipfile.BadZipFile,
            EOFError,
            UnicodeError,
            json.JSONDecodeError,
        ) as exc:
            raise ValueError("Trace 格式错误或文件不完整") from exc
        meta = dict(name=name, layers=depth, annotated=annotated)
        (run / MARK).write_text(json.dumps(meta), encoding="utf8")
        run.rename(logs / run_id)
    return dict(run=run_id, ranks=len(ranks), **meta)


def source_workspace(run, meta):
    """No invented step boundaries or causal links for unannotated exports."""
    files, clock = ta.select_trace_files(run / "vllm-profile")
    if not files or any(
        p.is_symlink() or not p.resolve().is_relative_to(run.resolve()) for p in files
    ):
        raise ValueError("Trace 文件不可用")
    sig = trace_signature(files)
    tracks = []
    count = 0
    duration = 0
    for i, file in enumerate(files):
        r = ta.read_rank_trace(file, i)
        if not r.kernels:
            raise ValueError("未找到 GPU 事件")
        lo = min(k.start for k in r.kernels)
        hi = max(k.end for k in r.kernels)
        if hi <= lo:
            raise ValueError("Trace 时间范围无效")
        span = ta.Step("source", lo, hi, False, r.kernels)
        spans = ta.timeline_spans(ta.step_intervals(span, {}, {}), lo, hi)
        tracks.append(
            dict(rank=r.rank, stage=0, file_index=i, origin_us=lo, spans=spans)
        )
        count += len(r.kernels)
        duration = max(duration, hi - lo)
    if trace_signature(files) != sig:
        raise ValueError("Trace 已变化，请刷新")
    t = dict(
        window_us=duration,
        ranks=tracks,
        peers=[],
        links=[],
        matched_total=0,
        sample_index=0,
        median_of=1,
        steps=1,
    )
    return dict(
        single=True,
        source_only=True,
        event_count=count,
        clock_sources={"b": clock},
        target_run=run.name,
        notice="原始 Trace · 各 Rank 按首个 GPU 事件归零，仅用于浏览。"
        + (
            "填写 Decoder 层数后重新分析可查看分层归因。"
            if meta["annotated"]
            else "没有 vLLM 步标记，未推断分层或跨卡同步。"
        ),
        comparison_issues=[],
        downloads=[],
        trace_versions={"b": trace_version(sig)},
        comparison=dict(
            b=dict(run=run.name, model=meta["name"], parallel=""),
            phases=dict(
                source=dict(
                    steps={"b": 0},
                    timeline={"b": t},
                    diagnostics={"b": None},
                    ranks={"b": []},
                )
            ),
        ),
    )
