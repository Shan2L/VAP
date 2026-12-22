"""Single-user run catalog and measured scaling reports."""

import json
import re
from pathlib import Path

from vap.analysis.scaling.analysis import analyze
from vap.analysis.scaling.inputs import Source
from vap.analysis.source_trace import source_workspace
from vap.server import settings
from vap.server.analysis import analyze_run, list_profile_runs, resolve_run_dir
from vap.server.trace_import import MARK, import_info

MAX_REPORT = 32 * 1024**2


def catalog() -> dict:
    return {
        "reports": reports(),
        "runs": list_profile_runs({"limit": 50}, workspace=True)["runs"],
        "gpu": Path("/dev/kfd").exists() and Path("/dev/dri").is_dir(),
        "docker": Path("/var/run/docker.sock").exists(),
    }


def layers(args: dict) -> dict:
    """Keep partial imports browsable without relaxing full-attribution checks."""
    if args.get("workspace") is True and args.get("run_dir"):
        run = resolve_run_dir(args["run_dir"])
        info = import_info(run)
        if info and (
            not info["annotated"] or not (args.get("num_layers") or info["layers"])
        ):
            return source_workspace(run, info)
    payload, report = analyze_run(args)
    return {**payload, "report_markdown": report.read_text(encoding="utf-8")}


def scaling(args: dict) -> dict:
    if "report" in args:
        return read_report(args["report"])
    return from_measurements(args)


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
