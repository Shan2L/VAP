"""Measure the selected cards from the web page, one test at a time."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from typing import Any

from vap.analysis import hardware
from vap.remote import machine, ssh
from vap.server import settings

DEVICE = re.compile(r"/dev/dri/renderD\d{1,4}")
# A comma would start another option of the mount.
FOLDER = re.compile(r"/[^,\"\x00-\x1f]{1,1023}")

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"running": False, "error": None}


def _selection(body: dict[str, Any]) -> tuple[str, list[str]]:
    devices = body.get("devices")
    if (
        not isinstance(devices, list)
        or not 1 <= len(devices) <= 64
        or not all(isinstance(d, str) and DEVICE.fullmatch(d) for d in devices)
    ):
        raise ValueError("请先选择要测试的卡")
    return ssh.resolve(str(body.get("host") or "")), sorted(set(devices))


def _weights(body: dict[str, Any]) -> str | None:
    path = body.get("weights")
    if not path:
        return None
    if (
        not isinstance(path, str)
        or not FOLDER.fullmatch(path)
        or ".." in path.split("/")
    ):
        raise ValueError("模型目录需要是绝对路径")
    return path


def running_on(host: str | None) -> bool:
    with _LOCK:
        return bool(_STATE["running"] and _STATE["host"] == host)


def _measure(action: Callable[..., Any], *args: Any) -> None:
    error = None
    try:
        action(*args)
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    with _LOCK:
        _STATE.update(running=False, error=error)


def start(body: dict[str, Any]) -> dict[str, Any]:
    """Test the hardware of the selected cards."""
    host, devices = _selection(body)
    work = (machine.measure, host, devices, _weights(body))
    with settings.RUN_LOCK:
        busy = settings.RUN_STATE["running"] and settings.RUN_STATE["host"] == host
    if busy:
        raise RuntimeError("这台机器正在跑实验，测试会互相干扰，请等实验结束")
    with _LOCK:
        if _STATE["running"]:
            raise RuntimeError(f"{_STATE['host']} 正在测试，请等它结束")
        _STATE.update(running=True, error=None, started=time.time(), host=host)
    threading.Thread(target=_measure, args=work, daemon=True).start()
    return status(body)


def _cards(profile: dict[str, Any], *keys: str) -> list[dict[str, Any]]:
    known = {card["pci"]: card for card in profile["cards"]}
    return [
        {key: card.get(key) for key in keys}
        | {"checked": bool(card.get("check")), "pci": pci}
        | {key: known[pci].get(key) for key in ("node", "link_gt_s", "link_width")}
        for pci, card in zip(profile["order"], profile["compute"], strict=True)
    ]


def _hardware(profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "measured": profile["measured"],
        "cards": _cards(profile, "memory_gb_s", "name"),
        "bench": profile["bench"],
        "faults": hardware.faults(profile),
    }


def status(body: dict[str, Any]) -> dict[str, Any]:
    """The running test, and the newest results that cover the selected cards."""
    host, devices = _selection(body)
    with _LOCK:
        state = dict(_STATE)
    mine = state.get("host") == host
    tested = machine.state(host, devices)
    return {
        "running": state["running"],
        "host": state.get("host"),
        "here": state["running"] and mine,
        "seconds": time.time() - state["started"] if state["running"] else None,
        "error": state["error"] if mine else None,
        "result": _hardware(tested) if tested else None,
    }


def overview(body: dict[str, Any]) -> dict[str, Any]:
    return machine.overview(ssh.resolve(str(body.get("host") or "")))
