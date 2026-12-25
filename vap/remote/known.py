"""The machines this VAP has connected to. Passwords are never written here."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from vap.runtime_paths import VAP_HOME

PATH = VAP_HOME / "known-machines.json"
_LOCK = threading.Lock()


def load() -> dict[str, dict[str, Any]]:
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(machines: dict[str, dict[str, Any]]) -> None:
    temp = PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(machines, ensure_ascii=False), encoding="utf-8")
    temp.chmod(0o600)
    for attempt in range(20):
        try:
            temp.replace(PATH)
            return
        except PermissionError:
            # Windows refuses while another process is reading the file.
            if attempt == 19:
                raise
            time.sleep(0.02)


def save(host: str, **facts: Any) -> None:
    with _LOCK:
        machines = load()
        machines[host] = machines.get(host, {}) | facts
        _write(machines)


def forget(host: str) -> None:
    with _LOCK:
        machines = load()
        if machines.pop(host, None) is not None:
            _write(machines)
