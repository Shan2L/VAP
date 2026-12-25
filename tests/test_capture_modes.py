from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from test_trace_attribution import rank_trace, step_kernels, write_traces
from test_v26_upgrades import make_pipeline, two_pass_config
from vap.analysis import attribution as ta
from vap.pipelines.services.benchmark import (
    profile_bench_args,
    timed_bench_args,
    warmup_bench_args,
)
from vap.pipelines.services.trace_postprocessor import TracePostprocessor
from vap.postprocess.phases import coverage, read_coverage
from vap.runners import CommandResult
from vap.validation import validate_runtime_config

PREFILL = "execute_context_4(4096)_generation_0(0)"
MIXED = "execute_context_1(1024)_generation_3(3)"


class CaptureModes(TestCase):
    def test_bench_owns_only_the_opted_in_profiler(self):
        for mode in ("prefill", "mixed", "full", "decode"):
            cfg = two_pass_config(
                capture_mode=mode,
                delay_iterations=12 if mode == "decode" else 0,
                max_iterations=0 if mode == "full" else 20,
            )
            runner = Mock()
            runner.process.run_shell.return_value = CommandResult(0)
            pipeline = make_pipeline(cfg, runner)
            pipeline._run_workload()
            runner.network.http_status.assert_not_called()
            warmup, timed, profiled = [
                c.args[0] for c in runner.process.run_shell.call_args_list
            ]
            self.assertNotIn("--profile", timed)
            self.assertNotIn("--save-result", warmup)
            self.assertEqual(profiled.split().count("--profile"), 1)
            for arg in cfg.vllm_deploy_args():
                self.assertNotIn("capture_mode", arg)
                self.assertNotIn("mixed_request_rate", arg)

    def test_warmup_is_one_wave_of_other_prompts(self):
        cfg = two_pass_config()
        cfg.vllm_bench_cfg.update(
            {
                "--num-prompts": 512,
                "--max-concurrency": 64,
                "--random-output-len": 1024,
                "--request-rate": 4,
                "--seed": 7,
            }
        )
        args = warmup_bench_args(cfg)
        value = lambda name: args[args.index(name) + 1]  # noqa: E731
        self.assertEqual(value("--num-prompts"), "64")
        self.assertEqual(value("--random-output-len"), "32")
        self.assertEqual(value("--seed"), "9")
        self.assertNotIn("--request-rate", args)
        self.assertEqual(cfg.vllm_bench_cfg["--num-prompts"], 512)
        cfg.vllm_bench_cfg["--num-warmups"] = 0
        self.assertIsNone(warmup_bench_args(cfg))

    def test_mixed_does_not_shape_timed_load_or_infer_slowdown(self):
        cfg = two_pass_config(
            capture_mode="mixed", delay_iterations=0, mixed_request_rate=9.5
        )
        cfg.vllm_bench_cfg["--request-rate"] = "inf"
        self.assertIn("inf", timed_bench_args(cfg))
        self.assertIn("9.5", profile_bench_args(cfg))
        self.assertEqual(cfg.vllm_bench_cfg["--request-rate"], "inf")
        self.assertIsNone(
            ta.profiler_slowdown(
                dict(
                    mixed_request_rate=9.5,
                    bench={"output_tok_s": 200},
                    bench_profiled={"output_tok_s": 100},
                )
            )
        )
        cfg.vllm_bench_cfg["--max-concurrency"] = 1
        self.assertIn(
            "profiler_cfg.capture_mode",
            [v["path"] for v in validate_runtime_config(cfg)],
        )

    def test_bad_windows(self):
        for mode, delay, limit in [
            ("prefill", 1, 5),
            ("full", 0, 5),
            ("decode", 0, 5),
            ("mixed", 1, 0),
            ("invalid", 0, 0),
        ]:
            with self.assertRaises(ValueError):
                two_pass_config(
                    capture_mode=mode, delay_iterations=delay, max_iterations=limit
                )

    def test_raw_coverage_and_attribution(self):
        for n in (1, 2):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp) / "vllm-profile"
                folder.mkdir()
                cfg = two_pass_config(capture_mode="prefill", delay_iterations=0)
                cfg.vllm_deploy_cfg = {"-tp": n}
                traces = []
                for i in range(n):
                    trace = rank_trace(i, step_kernels())
                    events = trace["traceEvents"]
                    annotations = [e for e in events if e["cat"] == "user_annotation"]
                    annotations[0]["name"] = PREFILL
                    annotations[-1]["name"] = MIXED
                    events.append(dict(annotations[0], cat="gpu_user_annotation"))
                    traces.append(trace)
                paths = write_traces(folder, traces)
                processor = TracePostprocessor(cfg, tmp, Mock(), [])
                processor.prepare_single_node_trace(str(folder))
                report = read_coverage(Path(tmp))
                self.assertEqual(report["status"], "hit")
                self.assertEqual(
                    report["ranges"], dict(prefill=[1, 1], decode=[1, 1], mixed=[1, 1])
                )
                self.assertEqual(len(report["ranks"]), n)
                result = ta.analyze(paths, ta.Layout(1))
                self.assertEqual(result["meta"]["phase_counts"], report["ranks"])
                self.assertEqual(set(result["phases"]), {"prefill", "decode"})

    def test_no_evidence_differs_from_missing_target(self):
        self.assertEqual(coverage("prefill", {"0": {}})["status"], "unknown")
        self.assertEqual(coverage("prefill", {"0": {"mixed": 5}})["status"], "miss")
        report = coverage("prefill", {"0": {"prefill": 2}, "1": {"decode": 1}})
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["ranges"]["prefill"], [0, 2])
        self.assertEqual(coverage("full", report["ranks"])["status"], "observed")
