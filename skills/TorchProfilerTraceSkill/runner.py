#!/usr/bin/env python3
"""Run TorchProfilerTraceSkill analyses.

Two entry points share one CLI:

- ``--run-dir DIR`` runs VAP's deterministic compute/communication attribution
  (vap.analysis.attribution) over the run's rank traces and prints a JSON
  summary. It does not need trace_processor.
- ``--query NAME`` / ``--all`` execute named, project-owned Perfetto SQL
  presets against a trace through trace_processor, as before.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

QUERY_FILE = Path(__file__).with_name("queries.yaml")
REPO_ROOT = Path(__file__).resolve().parents[2]


def load_queries() -> dict[str, str]:
    queries: dict[str, list[str]] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for raw_line in QUERY_FILE.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if not raw_line.startswith(" ") and raw_line.endswith(": |"):
            if current_name is not None:
                queries[current_name] = current_lines
            current_name = raw_line.split(":", 1)[0].strip()
            current_lines = []
            continue
        if current_name is not None:
            current_lines.append(
                raw_line[2:] if raw_line.startswith("  ") else raw_line
            )
    if current_name is not None:
        queries[current_name] = current_lines
    return {name: "\n".join(lines).strip() for name, lines in queries.items()}


def find_trace_processor() -> str:
    env_path = os.getenv("TRACE_PROCESSOR")
    if env_path:
        return env_path
    for candidate in (
        Path.cwd() / "bin" / "trace_processor",
        Path.cwd() / "trace_processor",
        Path("trace_processor"),
    ):
        if candidate.exists():
            return str(candidate)
    return "trace_processor"


def run_query(
    trace_processor: str, trace: Path, sql: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [trace_processor, "query", str(trace), sql],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def attribute_run(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> Path | None:
    """Attribute a run, print the JSON summary and return the run's merged
    trace (None when it has none)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from vap.analysis import attribution as ta

    try:
        result, outputs = ta.analyze_run(
            args.run_dir, num_layers=args.num_layers, tp=args.tp, pp=args.pp
        )
    except ValueError as exc:
        parser.error(str(exc))
    profile_dir = Path(result["meta"]["trace_dir"])
    timeline = result["meta"]["timeline"]
    summary = ta.agent_summary(result)
    summary["contention"] = {
        phase: entry["contention"]
        for phase, entry in summary["phases"].items()
        if "contention" in entry
    }
    summary["outputs"] = outputs
    summary["timeline"] = timeline
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    merged = sorted(profile_dir.glob("*merged_trace*.json*"))
    return merged[0] if merged else None


def main() -> int:
    queries = load_queries()
    parser = argparse.ArgumentParser(
        description="Attribute a VAP run and run TorchProfilerTraceSkill SQL presets."
    )
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--attribute",
        action="store_true",
        help="Attribute the run in --run-dir (implied by --run-dir)",
    )
    parser.add_argument("--tp", type=int, help="Tensor parallel size")
    parser.add_argument("--pp", type=int, help="Pipeline parallel size")
    parser.add_argument("--num-layers", type=int, help="Decoder layers")
    parser.add_argument("--query", choices=sorted(queries))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--trace-processor", default=find_trace_processor())
    args = parser.parse_args()

    sql_requested = args.all or args.query is not None
    if args.attribute and args.run_dir is None:
        parser.error("--attribute requires --run-dir")
    if args.run_dir is None and args.trace is None:
        parser.error("Use --trace FILE or --run-dir DIR")
    if args.run_dir is not None and not args.run_dir.is_dir():
        parser.error(f"Run directory does not exist: {args.run_dir}")
    for name in ("tp", "pp", "num_layers"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.limit < 1 or args.limit > 100:
        parser.error("--limit must be from 1 to 100")
    if args.run_dir is None:
        if not args.trace.is_file():
            parser.error(f"Trace does not exist: {args.trace}")
        if not sql_requested:
            parser.error("Use --query NAME or --all")
    else:
        if args.trace is not None and not args.trace.is_file():
            parser.error(f"Trace does not exist: {args.trace}")
        merged = attribute_run(parser, args)
        if not sql_requested:
            return 0
        if args.trace is None:
            if merged is None:
                parser.error("No merged trace in the run; pass --trace for SQL queries")
            args.trace = merged

    selected = sorted(queries) if args.all else [args.query]
    exit_code = 0
    for name in selected:
        sql = queries[name].format(limit=args.limit)
        print(f"\n## {name}\n")
        completed = run_query(args.trace_processor, args.trace, sql)
        if completed.stdout:
            print(completed.stdout.rstrip())
        if completed.stderr:
            print(completed.stderr.rstrip(), file=sys.stderr)
        if completed.returncode != 0:
            exit_code = completed.returncode
            print(
                f"Query failed with exit code {completed.returncode}", file=sys.stderr
            )
            if not args.all:
                break
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
