"""What a finished run says about its own software and cards."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from vap.analysis import runtime

HARDWARE = "hardware.json"
# vLLM prints everything of interest while starting; the rest is request logs.
START_BYTES = 4 * 1024**2


def _software(log: str) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    for key, pattern in (
        ("vllm", r"\bversion (\d\S+)"),
        ("rccl", r"\bnccl==(\S+)"),
        ("exchange", r"Using (\w+) all2all manager"),
        ("kv_tokens", r"GPU KV cache size: ([\d,]+) tokens"),
        ("weights_gib", r"Model loading took ([\d.]+) GiB"),
        ("kv_gib", r"Available KV cache memory: ([\d.]+) GiB"),
    ):
        match = re.search(pattern, log)
        if match:
            facts[key] = match.group(1)
    if "kv_tokens" in facts:
        facts["kv_tokens"] = int(facts["kv_tokens"].replace(",", ""))
    for key in ("weights_gib", "kv_gib"):
        if key in facts:
            facts[key] = float(facts[key])
    # Since V1 was removed vLLM no longer says which one it uses.
    if "Using V2 Model Runner" in log or "[model_runner.py:" in log:
        facts["runner"] = "V2"
    elif "[gpu_model_runner.py:" in log:
        facts["runner"] = "V1"
    if log:
        facts["default_moe_config"] = "Using default MoE config" in log
    return facts


def read(run_dir: Path) -> dict[str, Any]:
    try:
        with (run_dir / "vllm_deploy.log").open("rb") as source:
            log = source.read(START_BYTES).decode("utf-8", errors="replace")
    except OSError:
        log = ""
    facts = _software(log)
    try:
        cards = json.loads((run_dir / HARDWARE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cards = None
    if isinstance(cards, list) and all(isinstance(card, dict) for card in cards):
        facts["cards"] = cards
    load = runtime.summary(run_dir)
    if load:
        facts["runtime"] = load
    return facts
