"""Validate an incoming trace and atomically publish a run in the chosen directory."""

import gzip
import json
import math
import secrets
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from vap.analysis import attribution as ta

MAX_IMPORT = 2 * 1024**3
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


def upload(stream, length: int, *, logs: Path, name: str, depth: int = 0) -> dict:
    """Accept raw Trace files or VAP ZIPs. Never extract client paths or configs."""
    if not 0 < length <= MAX_IMPORT:
        raise ValueError("Trace 上限为 2 GiB")
    if len(name) > 255 or not 0 <= depth <= 1024:
        raise ValueError("文件名或层数无效")
    run_id = (
        "import_"
        + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_")
        + secrets.token_hex(4)
    )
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
