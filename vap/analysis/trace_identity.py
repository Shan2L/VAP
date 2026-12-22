"""Versioned rank-file selections shared by collection and analysis."""

import hashlib
import json
from pathlib import Path


def trace_signature(files: list[Path]) -> list[list[str | int]]:
    signature = []
    for path in files:
        try:
            stat = path.stat()
            entry: list[str | int] = [
                str(path),
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                stat.st_ino,
            ]
            # A small slice can be rewritten within a single filesystem clock tick.
            # Bound the extra work per rank. Large profiles stay metadata-only.
            limit = 64 * 1024
            if stat.st_size <= limit:
                with path.open("rb") as stream:
                    entry.append(hashlib.sha256(stream.read(limit)).hexdigest())
        except OSError as exc:
            raise ValueError(f"Trace unavailable during analysis: {path.name}") from exc
        signature.append(entry)
    return signature


def trace_version(signature: list[list[str | int]]) -> str:
    """Bind a browser selection to the exact ordered rank files used for analysis."""
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()
