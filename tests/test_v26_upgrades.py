from __future__ import annotations

import gzip
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call

from test_security_and_runtime import example_payload
from vap import config, validation
from vap.analysis.attribution import (
    CATEGORIES,
    STEP_KEY,
    Layout,
    Topology,
    agent_summary,
    analysis_findings,
    analyze,
    profiler_slowdown,
    render_analysis_markdown,
    write_analysis,
)
from vap.pipelines import torch_profiling_pipeline as torch_pipeline
from vap.pipelines.services import benchmark as benchmark_service
from vap.pipelines.services import profiler as profiler_service
from vap.runners import CommandResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER = PROJECT_ROOT / "skills" / "TorchProfilerTraceSkill" / "runner.py"


def two_pass_config(**profiler: object) -> config.VAPConfig:
    payload = example_payload()
    payload["profiler_cfg"].update({"two_pass": True, "profile_num_prompts": 16})
    payload["profiler_cfg"].update(profiler)
    return config.VAPConfig.model_validate(payload)


class TwoPassConfigTests(unittest.TestCase):
    def test_defaults_keep_original_prompt_count(self) -> None:
        parsed = config.VAPConfig.model_validate(example_payload())
        self.assertFalse(parsed.profiler_cfg.two_pass)
        self.assertIsNone(parsed.profiler_cfg.profile_num_prompts)
        args = benchmark_service.profile_bench_args(parsed)
        self.assertEqual(args[args.index("--num-prompts") + 1], "1024")

    def test_two_pass_fields_do_not_reach_vllm_serve(self) -> None:
        parsed = two_pass_config()
        keys = parsed.build_profiler_cli_args_dict()
        self.assertIn("--profiler-config.profiler", keys)
        self.assertFalse(
            any("two_pass" in key or "profile_num_prompts" in key for key in keys)
        )
        deploy = parsed.vllm_deploy_args()
        self.assertFalse(
            any(
                "two_pass" in token or "profile_num_prompts" in token
                for token in deploy
            )
        )

    def test_profile_num_prompts_overrides_only_the_profiled_args(self) -> None:
        parsed = two_pass_config()
        profiled = benchmark_service.profile_bench_args(parsed)
        self.assertEqual(profiled[profiled.index("--num-prompts") + 1], "16")
        clean = parsed.vllm_bench_args()
        self.assertEqual(clean[clean.index("--num-prompts") + 1], "1024")
        self.assertEqual(parsed.vllm_bench_cfg["--num-prompts"], 1024)
        without = two_pass_config(profile_num_prompts=None)
        args = benchmark_service.profile_bench_args(without)
        self.assertEqual(args[args.index("--num-prompts") + 1], "1024")
        self.assertNotIn("--save-result", profiled)
        self.assertIn("--seed", profiled)

    def test_short_capture_warns_when_delay_exceeds_profile_workload(self) -> None:
        parsed = two_pass_config(profile_num_prompts=4, delay_iterations=32)
        parsed.vllm_bench_cfg.update(
            {
                "--dataset-name": "random",
                "--random-output-len": 32,
                "--max-concurrency": 4,
            }
        )
        self.assertEqual(validation.estimated_engine_steps(parsed), 32)
        self.assertIn(
            "profiler_cfg.delay_iterations",
            [w["path"] for w in validation.build_profiler_warnings(parsed)],
        )
        self.assertEqual(parsed.vllm_bench_cfg["--num-prompts"], 1024)

    def test_shorter_profile_is_not_a_slowdown_measurement(self) -> None:
        header = {
            "bench": {"requests": 1024, "output_tok_s": 100},
            "bench_profiled": {"requests": 16, "output_tok_s": 60},
        }
        self.assertIsNone(profiler_slowdown(header))
        header["bench_profiled"]["requests"] = 1024
        self.assertAlmostEqual(profiler_slowdown(header), 0.4)

    def test_profile_num_prompts_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            two_pass_config(profile_num_prompts=0)

    def test_two_pass_requires_enabled_profiler(self) -> None:
        errors = validation.validate_runtime_config(two_pass_config(enable=False))
        self.assertIn("profiler_cfg.two_pass", [error["path"] for error in errors])
        message = next(e for e in errors if e["path"] == "profiler_cfg.two_pass")
        self.assertIn("profiler_cfg.enable=true", message["message"])
        ok = validation.validate_runtime_config(two_pass_config())
        self.assertNotIn("profiler_cfg.two_pass", [error["path"] for error in ok])


def make_pipeline(parsed: config.VAPConfig, runner: Mock):
    pipeline = torch_pipeline.TorchProfilingPipeline.__new__(
        torch_pipeline.TorchProfilingPipeline
    )
    pipeline.config = parsed
    pipeline.master_runner = runner
    pipeline.profiler = profiler_service.ProfilerLifecycle(parsed, runner)
    pipeline.benchmark = benchmark_service.BenchmarkLifecycle(parsed, runner)
    return pipeline


class TwoPassPipelineTests(unittest.TestCase):
    def test_orchestration_order_with_mocked_services(self) -> None:
        parsed = two_pass_config()
        pipeline = make_pipeline(parsed, Mock())
        pipeline.profiler = Mock(enabled=True)
        pipeline.benchmark = Mock()
        manager = Mock()
        manager.attach_mock(pipeline.profiler, "profiler")
        manager.attach_mock(pipeline.benchmark, "benchmark")

        pipeline._run_workload()

        self.assertEqual(
            manager.mock_calls,
            [
                call.benchmark.run(),
                call.profiler.start(),
                call.benchmark.run_profiled(),
                call.profiler.stop(),
            ],
        )

    def test_clean_pass_runs_before_profiler_and_logs_separately(self) -> None:
        events: list[str] = []
        runner = Mock()
        statuses = iter([200, 204])

        def http_status(url: str, **_kwargs: object) -> int:
            events.append("start" if "start_profile" in url else "stop")
            return next(statuses)

        def run_shell(command: str, **_kwargs: object) -> CommandResult:
            events.append(command)
            return CommandResult(0)

        runner.network.http_status.side_effect = http_status
        runner.process.run_shell.side_effect = run_shell
        pipeline = make_pipeline(two_pass_config(), runner)

        pipeline._run_workload()

        self.assertEqual(len(events), 5)
        warmup, clean, start, profiled, stop = events
        self.assertIn("vllm_bench_warmup.log", warmup)
        self.assertIn("tee /app/VAP/log/vllm_bench.log", clean)
        self.assertIn("--num-prompts 1024", clean)
        self.assertEqual(start, "start")
        self.assertIn("tee /app/VAP/log/vllm_bench_profile.log", profiled)
        self.assertIn("--num-prompts 16", profiled)
        self.assertEqual(stop, "stop")
        self.assertFalse(pipeline.profiler.active)

    def test_failed_profiled_pass_still_stops_the_profiler(self) -> None:
        runner = Mock()
        runner.network.http_status.side_effect = [200, 204]
        runner.process.run_shell.side_effect = [
            CommandResult(0),
            CommandResult(0),
            RuntimeError("profiled bench crashed"),
        ]
        pipeline = make_pipeline(two_pass_config(), runner)

        with self.assertRaisesRegex(RuntimeError, "profiled bench crashed"):
            pipeline._run_workload()

        self.assertEqual(runner.network.http_status.call_count, 2)

    def test_failed_clean_pass_never_starts_the_profiler(self) -> None:
        runner = Mock()
        runner.process.run_shell.side_effect = RuntimeError("clean bench crashed")
        pipeline = make_pipeline(two_pass_config(), runner)

        with self.assertRaisesRegex(RuntimeError, "clean bench crashed"):
            pipeline._run_workload()

        runner.network.http_status.assert_not_called()

    def test_default_still_runs_two_passes(self) -> None:
        parsed = config.VAPConfig.model_validate(example_payload())
        pipeline = make_pipeline(parsed, Mock())
        pipeline.profiler = Mock(enabled=True)
        pipeline.benchmark = Mock()

        pipeline._run_workload()

        pipeline.benchmark.run.assert_called_once_with()
        pipeline.benchmark.run_profiled.assert_called_once_with()
        pipeline.profiler.start.assert_called_once_with()
        pipeline.profiler.stop.assert_called_once_with()

    def test_disabled_profiler_ignores_two_pass(self) -> None:
        parsed = two_pass_config(enable=False)
        pipeline = make_pipeline(parsed, Mock())
        pipeline.benchmark = Mock()

        pipeline._run_workload()

        pipeline.benchmark.run.assert_called_once_with()


STEP_US = 120.0
STEP_NAME = "execute_context_0(0)_generation_4(4)"
COMPUTE_STREAM, ALL_GATHER_STREAM, ALL_TO_ALL_STREAM = 1, 2, 0
# kernels of one step: (start, end, name, stream, collective op or None)
OVERLAP_STEP = [
    (0.0, 50.0, "Cijk_Alik_Bljk_BBS_BH_MT64x64", COMPUTE_STREAM, None),
    (50.0, 100.0, "kernel_unified_attention_2d", COMPUTE_STREAM, None),
    (10.0, 90.0, "ncclDevKernel_AllGather", ALL_GATHER_STREAM, "_allgather_base"),
    (15.0, 85.0, "ncclDevKernel_AllToAll", ALL_TO_ALL_STREAM, "all_to_all"),
]
ALONE_STEP = [
    (0.0, 50.0, "Cijk_Alik_Bljk_BBS_BH_MT64x64", COMPUTE_STREAM, None),
    (50.0, 100.0, "kernel_unified_attention_2d", COMPUTE_STREAM, None),
    (20.0, 30.0, "ncclDevKernel_AllToAll", ALL_TO_ALL_STREAM, "all_to_all"),
    (60.0, 80.0, "ncclDevKernel_AllGather", ALL_GATHER_STREAM, "_allgather_base"),
]


def rank_trace(step_kernels: list[list[tuple]]) -> dict:
    events = []
    for step, kernels in enumerate(step_kernels):
        gpu_t0 = 1000.0 + STEP_US * step
        cpu_t0 = gpu_t0 - 500.0
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": STEP_NAME,
                "pid": 1,
                "tid": 7,
                "ts": cpu_t0,
                "dur": 100.0,
            }
        )
        for index, (start, end, name, stream, collective) in enumerate(kernels):
            correlation = step * 100 + index
            events.append(
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": "hipLaunchKernel",
                    "pid": 1,
                    "tid": 7,
                    "ts": cpu_t0 + 1 + index,
                    "dur": 0.5,
                    "args": {"correlation": correlation},
                }
            )
            args = {"correlation": correlation, "stream": stream}
            if collective:
                args["Collective name"] = collective
                args["Process Group Ranks"] = "[0, 1]"
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": name,
                    "pid": 0,
                    "tid": stream,
                    "ts": gpu_t0 + start,
                    "dur": end - start,
                    "args": args,
                }
            )
    return {"traceEvents": events, "baseTimeNanoseconds": 1_700_000_000_000_000_000}


def write_rank_traces(profile_dir: Path) -> list[Path]:
    # Four complete steps (the last of five is dropped as incomplete).
    pattern = [OVERLAP_STEP, ALONE_STEP, OVERLAP_STEP, ALONE_STEP, OVERLAP_STEP]
    profile_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for rank in range(2):
        path = (
            profile_dir / f"dp0_pp0_tp{rank}_dcp0_ep0_rank{rank}.1700.pt.trace.json.gz"
        )
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            json.dump(rank_trace(pattern), handle)
        paths.append(path)
    return paths


class StreamContentionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.files = write_rank_traces(Path(self.tmp.name) / "vllm-profile")
        self.result = analyze(self.files, Layout(1), Topology(tp=2))
        self.decode = self.result["phases"]["decode"]

    def test_exclusive_categories_still_sum_to_the_step(self) -> None:
        self.assertEqual(len(CATEGORIES), 13)
        self.assertEqual(self.result["meta"]["categories"], list(CATEGORIES))
        self.assertEqual(self.decode["steps"], 4)
        for values in [
            *self.decode["per_rank"][STEP_KEY].values(),
            self.decode["mean"][STEP_KEY],
        ]:
            self.assertAlmostEqual(
                sum(values[c] for c in CATEGORIES), STEP_US, places=6
            )

    def test_contention_measures_concurrency_and_inflation(self) -> None:
        contention = self.decode["contention"]
        self.assertEqual(contention["rank_steps"], 8)
        self.assertAlmostEqual(contention["step_us"], STEP_US)
        # Overlap steps: all_gather 10-90 and all_to_all 15-85 share 70 us.
        self.assertAlmostEqual(contention["concurrent_comm_us"], 35.0)
        self.assertAlmostEqual(contention["concurrent_comm_share"], 35.0 / STEP_US)
        self.assertAlmostEqual(contention["comm_busy_us"], 55.0)
        self.assertAlmostEqual(contention["share_of_comm_busy"], 35.0 / 55.0)
        self.assertEqual(len(contention["pairs"]), 1)
        pair = contention["pairs"][0]
        self.assertEqual(pair["pair"], "all_gather + all_to_all")
        self.assertAlmostEqual(pair["us_per_step"], 35.0)
        self.assertAlmostEqual(pair["share_of_step"], 35.0 / STEP_US)

        ops = {row["op"]: row for row in contention["ops"]}
        all_to_all = ops["all_to_all"]
        self.assertEqual(all_to_all["alone_count"], 4)
        self.assertEqual(all_to_all["concurrent_count"], 4)
        self.assertEqual(all_to_all["alone_median_us"], 10.0)
        self.assertEqual(all_to_all["concurrent_median_us"], 70.0)
        self.assertEqual(all_to_all["inflation_ratio"], 7.0)
        self.assertEqual(ops["all_gather"]["inflation_ratio"], 4.0)

    def test_no_contention_without_a_second_comm_stream(self) -> None:
        single = [[k for k in OVERLAP_STEP if k[3] != ALL_GATHER_STREAM]] * 3
        path = Path(self.tmp.name) / "single"
        path.mkdir()
        files = []
        for rank in range(2):
            file = path / f"dp0_pp0_tp{rank}_dcp0_ep0_rank{rank}.1700.pt.trace.json.gz"
            with gzip.open(file, "wt", encoding="utf-8") as handle:
                json.dump(rank_trace(single), handle)
            files.append(file)
        result = analyze(files, Layout(1), Topology(tp=2))
        contention = result["phases"]["decode"]["contention"]
        self.assertEqual(contention["concurrent_comm_us"], 0.0)
        self.assertEqual(contention["pairs"], [])
        self.assertIsNone(contention["ops"][0]["inflation_ratio"])
        self.assertFalse(
            any("different streams" in f["text"] for f in analysis_findings(result))
        )
        self.assertNotIn(
            "Multi-stream communication contention", render_analysis_markdown(result)
        )

    def test_findings_summary_and_reports_carry_the_contention(self) -> None:
        texts = [f["text"] for f in analysis_findings(self.result)]
        finding = next(text for text in texts if "different streams" in text)
        self.assertIn("all_gather + all_to_all", finding)
        self.assertIn("all_to_all takes 10.0 µs alone but 70.0 µs", finding)
        self.assertIn("7.0x inflation", finding)

        summary = agent_summary(self.result)["phases"]["decode"]["contention"]
        self.assertEqual(summary["concurrent_comm_us"], 35.0)
        self.assertEqual(summary["pairs"][0]["pair"], "all_gather + all_to_all")
        self.assertEqual(
            {row["op"]: row["inflation_ratio"] for row in summary["ops"]}["all_to_all"],
            7.0,
        )

        markdown = render_analysis_markdown(self.result)
        self.assertIn("### Multi-stream communication contention", markdown)
        self.assertIn("| all_gather + all_to_all |", markdown)
        self.assertIn("| all_to_all | 4 | 4 | 10.0 | 70.0 | 7.0 |", markdown)

        outputs = write_analysis(self.result, Path(self.tmp.name) / "out")
        html = Path(outputs["html"]).read_text(encoding="utf-8")
        self.assertIn("Multi-stream communication contention", html)
        self.assertIn("all_gather + all_to_all", html)
        saved = json.loads(Path(outputs["json"]).read_text(encoding="utf-8"))
        self.assertIn("contention", saved["phases"]["decode"])


def run_runner(*args: str, **kwargs: object) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        text=True,
        capture_output=True,
        check=False,
        env=env,
        **kwargs,
    )


class SkillRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name) / "run"
        self.files = write_rank_traces(self.run_dir / "vllm-profile")

    def test_attribute_needs_no_trace_processor(self) -> None:
        completed = run_runner(
            "--run-dir",
            str(self.run_dir),
            "--attribute",
            "--num-layers",
            "1",
            "--tp",
            "2",
            "--trace-processor",
            "/nonexistent/trace_processor",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["world_size"], 2)
        self.assertIn("decode", payload["phases"])
        self.assertIn("layers", payload["phases"]["decode"])
        self.assertIn("matched_steps", payload["quality"])
        contention = payload["contention"]["decode"]
        self.assertEqual(contention["concurrent_comm_us"], 35.0)
        self.assertEqual(contention["pairs"][0]["pair"], "all_gather + all_to_all")
        self.assertTrue(
            any("different streams" in f["text"] for f in payload["findings"])
        )
        for key in ("json", "csv", "html", "markdown"):
            self.assertTrue(Path(payload["outputs"][key]).is_file(), key)

    def test_headless_run_preserves_comparison_metadata(self) -> None:
        (self.run_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_cfg": {"model_name": "test-model"},
                    "vllm_bench_cfg": {"--num-prompts": 64, "--max-concurrency": 4},
                    "vllm_deploy_cfg": {"-tp": 2},
                }
            )
        )
        for suffix, n in [("", 64), ("_profile", 16)]:
            (self.run_dir / f"vllm_bench{suffix}.log").write_text(
                f"Successful requests: {n}\nOutput token throughput (tok/s): {n}.0\n"
            )
        completed = run_runner("--run-dir", str(self.run_dir), "--num-layers", "1")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        saved = json.loads(
            Path(json.loads(completed.stdout)["outputs"]["json"]).read_text()
        )
        meta = saved["meta"]
        self.assertEqual(meta["workload"]["--num-prompts"], 64)
        self.assertEqual(meta["bench_profiled"]["requests"], 16)
        self.assertTrue(meta["measurement_id"])
        self.assertEqual(meta["timing_source"], "profiler_off")

    def test_run_dir_alone_attributes(self) -> None:
        completed = run_runner("--run-dir", str(self.run_dir), "--num-layers", "1")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("outputs", json.loads(completed.stdout))

    def test_attribution_is_followed_by_sql_drill_down(self) -> None:
        if os.name == "nt":
            fake = Path(self.tmp.name) / "trace_processor.cmd"
            fake.write_text("@echo off\r\necho sql-rows\r\n", encoding="utf-8")
        else:
            fake = Path(self.tmp.name) / "trace_processor"
            fake.write_text("#!/bin/sh\necho sql-rows\n", encoding="utf-8")
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        completed = run_runner(
            "--run-dir",
            str(self.run_dir),
            "--num-layers",
            "1",
            "--trace",
            str(self.files[0]),
            "--query",
            "trace_overview",
            "--trace-processor",
            str(fake),
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload, end = json.JSONDecoder().raw_decode(completed.stdout)
        self.assertIn("contention", payload)
        self.assertEqual(
            completed.stdout[end:].split(), ["##", "trace_overview", "sql-rows"]
        )

    def test_sql_drill_down_needs_a_trace_when_the_run_has_no_merged_one(self) -> None:
        completed = run_runner(
            "--run-dir",
            str(self.run_dir),
            "--num-layers",
            "1",
            "--query",
            "trace_overview",
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("No merged trace", completed.stderr)

    def test_legacy_trace_only_usage_is_unchanged(self) -> None:
        missing = run_runner(
            "--trace", str(self.run_dir / "none.json"), "--query", "trace_overview"
        )
        self.assertEqual(missing.returncode, 2)
        self.assertIn("Trace does not exist", missing.stderr)
        no_query = run_runner("--trace", str(self.files[0]))
        self.assertEqual(no_query.returncode, 2)
        self.assertIn("Use --query NAME or --all", no_query.stderr)
        neither = run_runner()
        self.assertEqual(neither.returncode, 2)
        self.assertIn("--trace FILE or --run-dir DIR", neither.stderr)

    def test_attribute_requires_a_run_dir(self) -> None:
        completed = run_runner("--trace", str(self.files[0]), "--attribute")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--attribute requires --run-dir", completed.stderr)


if __name__ == "__main__":
    unittest.main()
