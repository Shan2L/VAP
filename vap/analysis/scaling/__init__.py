"""Offline, repeated-run tensor-parallel scaling analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import Goal, analyze
from .inputs import sources
from .report import write_report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="vap scaling")
    sub = parser.add_subparsers(required=True)
    command = sub.add_parser(
        "analyze", help="Compare offline VAP runs with the same workload"
    )
    command.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Version 1 JSON manifest or legacy TP sweep TSV",
    )
    command.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for scaling.json, summary.md and index.html",
    )
    command.add_argument(
        "--hardware", help="Hardware baseline for runs without a hardware label"
    )
    command.add_argument(
        "--log-root", type=Path, help="Relocated log directory for TSV input"
    )
    command.add_argument(
        "--ttft-s", type=float, help="Time to first token limit in seconds"
    )
    command.add_argument(
        "--tpot-ms", type=float, help="Time per output token limit in milliseconds"
    )
    command.add_argument(
        "--attainment", type=float, help="Required joint fraction, e.g. 0.95"
    )
    command.add_argument(
        "--include-latencies",
        action="store_true",
        help="Include per-request [TTFT seconds, TPOT milliseconds] pairs in scaling.json for local SLO evaluation",
    )
    args = parser.parse_args(argv)
    targets = [args.ttft_s, args.tpot_ms, args.attainment]
    if any(x is None for x in targets) and not all(x is None for x in targets):
        parser.error("Supply --ttft-s, --tpot-ms and --attainment together")
    try:
        goal = Goal(*targets) if args.ttft_s is not None else None
        entries = sources(args.manifest, args.hardware, args.log_root)
        result = analyze(entries, goal, include_latencies=args.include_latencies)
        write_report(result, args.out)
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(
        f"{result['timed_runs']} timed runs, {len(result['groups'])} groups, "
        f"{len(result['issues'])} input issues. See {args.out / 'index.html'}"
    )
    return 0 if result["groups"] and not result["issues"] else 1
