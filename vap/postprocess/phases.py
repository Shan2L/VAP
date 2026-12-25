"""Phase coverage counts vLLM CPU step annotations, never GPU copies."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

PHASES = ("prefill", "decode", "mixed")
REPORT = "phase_coverage.json"
logger = logging.getLogger("VAP")

_STEP_RE = re.compile(r"^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")


def step_phase(name: str) -> str:
    match = _STEP_RE.match(name)
    if match is None:
        return "unknown"
    contexts, generations = int(match.group(1)), int(match.group(3))
    if contexts and generations:
        return "mixed"
    if contexts:
        return "prefill"
    return "decode" if generations else "empty"


def count_event(counts: dict[str, int], event: dict) -> None:
    if (
        not isinstance(event, dict)
        or event.get("cat") != "user_annotation"
        or event.get("ph") != "X"
        or not isinstance(event.get("ts"), (float, int))
        or not isinstance(event.get("dur"), (float, int))
    ):
        return
    phase = step_phase(str(event.get("name", "")))
    if phase in PHASES:
        counts[phase] = counts.get(phase, 0) + 1


def coverage(mode: str, ranks: dict[str, dict[str, int]]) -> dict:
    # Report a range, never sum replicated steps across TP ranks.
    ranges = {}
    for phase in PHASES:
        values = [row.get(phase, 0) for row in ranks.values()]
        ranges[phase] = [min(values, default=0), max(values, default=0)]
    if not any(high for low, high in ranges.values()):
        status = "unknown"
    elif mode in PHASES:
        low, high = ranges[mode]
        status = "hit" if low else "partial" if high else "miss"
    else:
        # An unrestricted window does not prove that all requests were traced.
        status = "observed"
    return dict(mode=mode, status=status, ranges=ranges, ranks=ranks)


def save_coverage(folder: Path, mode: str, ranks: dict[str, dict[str, int]]) -> None:
    report = coverage(mode, ranks)
    log = logger.info if report["status"] in {"hit", "observed"} else logger.warning
    log(
        "Trace phase coverage (%s, %s), min/max steps per rank: %s",
        mode,
        report["status"],
        report["ranges"],
    )
    try:
        temp = folder / (REPORT + ".tmp")
        temp.write_text(json.dumps(report), encoding="utf-8")
        temp.replace(folder / REPORT)
    except OSError as exc:
        logger.warning("Could not save phase coverage: %s", exc)


def read_coverage(folder: Path) -> dict | None:
    path = folder / REPORT
    try:
        if path.is_symlink() or path.stat().st_size > 1024 * 1024:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("ranges"), dict):
            return data
    except (OSError, ValueError):
        pass
    return None
