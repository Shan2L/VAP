"""Optional CPU-only AOT evidence collection around an existing VAP run."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from vap.analysis import autotune, tuning_evidence

logger = logging.getLogger("VAP")


def _probe(runner, code, *args):
    result = runner.process.run(
        ["timeout", "20", "python", "-I", "-c", code, *args], demux=True
    )
    if result.exit_code != 0 or len(result.stdout) > tuning_evidence.MAX_BYTES:
        raise ValueError("No usable tuning inventory")
    return result.stdout_text


def mark(runners):
    result = []
    for runner in runners:
        try:
            stamp = int(_probe(runner, "import time;print(time.time_ns())"))
            if stamp > 0:
                result.append((runner, str(stamp)))
        except Exception as exc:
            logger.info(
                "Skipping optional Triton probe on a runner (%s)", type(exc).__name__
            )
    return result


def collect(markers):
    rows = []
    for runner, stamp in markers:
        try:
            source = Path(autotune.__file__).read_text(encoding="utf-8")
            data = _probe(runner, source, "--collect-since", stamp)
            rows.extend(tuning_evidence.validate_workers(json.loads(data)))
        except Exception as exc:
            logger.warning(
                "Triton cache inventory unavailable on a runner (%s)",
                type(exc).__name__,
            )
    return rows


def save(profile_dir, rows):
    try:
        tuning_evidence.persist(profile_dir, rows)
    except Exception as exc:
        logger.warning("Optional Triton snapshot skipped (%s)", type(exc).__name__)
