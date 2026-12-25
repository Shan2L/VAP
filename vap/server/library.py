"""Trace data of one run for the browser, and what this computer offers."""

from pathlib import Path

from vap.analysis.source_trace import source_workspace
from vap.server.analysis import analyze_run, resolve_run_dir
from vap.server.trace_import import import_info


def catalog() -> dict:
    return {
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
