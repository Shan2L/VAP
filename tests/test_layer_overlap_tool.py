from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_trace_attribution import rank_trace, step_kernels, write_traces
from vap.agent import analysis as agent_analysis
from vap.agent import tools as agent_tools
from vap.agent.runtime import VAPAgentRuntime
from vap.analysis import attribution
from vap.analysis import report as analysis_report
from vap.server import analysis as server
from vap.server import artifacts, settings


class LayerOverlapToolTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.logs = root / "logs"
        self.logs.mkdir()
        self.model_root = root / "models"
        model_dir = self.model_root / "org" / "tiny"
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
        patcher = patch.object(settings, "LOGS_DIR", self.logs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def current_run(self, run_dir: Path) -> contextlib.ExitStack:
        snapshot = {"run_dir": str(run_dir), "started_at": None}
        stack = contextlib.ExitStack()
        stack.enter_context(
            patch.object(artifacts, "get_run_state_snapshot", return_value=snapshot)
        )
        return stack

    def make_run(self, name: str, ranks: int, late_attention: float = 0.0) -> Path:
        run_dir = self.logs / name
        (run_dir / "vllm-profile").mkdir(parents=True)
        config = {
            "model_cfg": {"model_name": "org/tiny", "model_path": str(self.model_root)},
            "vllm_deploy_cfg": {"-tp": ranks},
        }
        (run_dir / "config.json").write_text(json.dumps(config))
        traces = [
            rank_trace(rank, step_kernels(late_attention=late_attention))
            for rank in range(ranks)
        ]
        write_traces(run_dir / "vllm-profile", traces)
        return run_dir

    def test_single_workspace_distinguishes_raw_markers_and_complete_steps(self):
        self.make_run("old_trace", 2)
        args = {"run_dir": "old_trace", "workspace": True}
        for cached in (False, True):
            payload, _ = server.analyze_run(args)
            self.assertEqual(payload["cached"], cached)
            pair = payload["comparison"]
            summary = pair["b"]["phase_coverage"]
            self.assertEqual(summary["ranges"]["decode"], [3, 3])
            self.assertEqual(summary["ranges"]["prefill"], [0, 0])
            self.assertEqual(pair["phases"]["decode"]["steps"]["b"], 2)

    def test_reports_every_layer_with_layer_count_from_model_config(self) -> None:
        self.make_run("run_tp2", 2)

        data = server.analyze_layer_overlap({"run_dir": "run_tp2"})

        self.assertFalse(data["cached"])
        self.assertEqual(data["model"], "org/tiny")
        self.assertEqual(data["layout"]["num_layers"], 1)
        decode = data["phases"]["decode"]
        self.assertEqual(data["parallel"], "TP2")
        self.assertEqual(
            [row[0] for row in decode["layers"]["rows"]], ["pre", "L0", "post"]
        )
        self.assertEqual(
            decode["layers"]["columns"][:3], ["Segment", "Wall µs", "Compute µs"]
        )
        self.assertTrue(data["findings"])
        report = self.logs / "run_tp2" / "attribution" / "attribution_report.md"
        self.assertIn(
            "unknown model, TP2",
            report.read_text(encoding="utf-8").replace("org/tiny", "unknown model"),
        )
        self.assertEqual(
            data["downloads"][0]["download_url"],
            "/api/attribution/file?run_dir=run_tp2&name=attribution_report.md",
        )
        self.assertTrue(server.analyze_layer_overlap({"run_dir": "run_tp2"})["cached"])

    def test_analysis_is_told_how_the_experts_exchange_data(self) -> None:
        run = self.make_run("moe", 2)
        (run / "vllm_deploy.log").write_text(
            "INFO Using AgRsAll2AllManager all2all manager.\n"
        )
        with patch.object(
            server.ta, "analyze", side_effect=attribution.analyze
        ) as analyze:
            server.run_attribution(run, {})
        self.assertEqual(analyze.call_args.kwargs["manager"], "AgRsAll2AllManager")

    def test_missing_rank_invalidates_cached_and_fresh_reports(self) -> None:
        run = self.make_run("partial", 4)
        config = run / "config.json"
        data = json.loads(config.read_text())
        data["vllm_deploy_cfg"] = {"-tp": 2, "-pp": 2}
        config.write_text(json.dumps(data))
        server.run_attribution(run, {})
        next((run / "vllm-profile").glob("*rank3*")).unlink()
        for refresh in (False, True):
            with self.assertRaisesRegex(ValueError, "Incomplete or duplicate rank"):
                server.run_attribution(run, {"refresh": refresh})

    def test_replaced_rank_with_preserved_timestamp_invalidates_cache(self) -> None:
        run = self.make_run("replaced", 2)
        server.run_attribution(run, {})
        trace = next((run / "vllm-profile").glob("*rank1*"))
        replacement = run / "replacement"
        shutil.copy2(trace, replacement)
        replacement.replace(trace)
        self.assertFalse(server.run_attribution(run, {})[2])
        self.assertTrue(server.run_attribution(run, {})[2])

    def test_cached_input_change_during_lookup_is_rejected(self) -> None:
        run = self.make_run("racing", 2)
        server.run_attribution(run, {})
        trace = next((run / "vllm-profile").glob("*rank1*"))
        original = server.load_cached_attribution

        def change_after_lookup(*args):
            cached = original(*args)
            os.utime(trace, (1, 1))
            return cached

        with patch.object(
            server, "load_cached_attribution", side_effect=change_after_lookup
        ):
            with self.assertRaisesRegex(ValueError, "changed during analysis"):
                server.run_attribution(run, {})

    def test_compares_tp_sizes_against_linear_scaling(self) -> None:
        self.make_run("run_tp2", 2)
        self.make_run("run_tp4", 4)

        data = server.compare_runs({"base_run": "run_tp2", "target_run": "run_tp4"})

        self.assertEqual((data["base_run"], data["target_run"]), ("run_tp2", "run_tp4"))
        self.assertEqual(data["comparison"]["mode"], "scaling")
        self.assertEqual(data["comparison"]["phases"]["decode"]["ideal_speedup"], 2.0)
        self.assertEqual(
            (data["comparison"]["a"]["parallel"], data["comparison"]["b"]["parallel"]),
            ("TP2", "TP4"),
        )
        decode = data["comparison"]["phases"]["decode"]
        self.assertNotIn("layers", decode)
        # The agent gets the four kinds of time per GPU and stage, not the
        # per-category breakdowns or the token timeline of the page.
        for key in ("round", "layer_sum", "non_layer", "parts", "groups", "timeline"):
            self.assertNotIn(key, decode)
        pillars = {"compute", "communication", "pipeline", "idle"}
        self.assertEqual(set(decode["pillars"]["a"]), pillars)
        self.assertEqual(set(decode["ranks"]["b"][0]) - {"rank", "stage"}, pillars)
        self.assertEqual(
            set(decode["stages"]["a"][0]) - {"stage", "ranks", "layers"}, pillars
        )
        self.assertEqual((decode["work"]["a"]["tp"], decode["work"]["b"]["tp"]), (2, 4))
        self.assertLess(len(json.dumps(data, ensure_ascii=False)), 16000)
        for suffix in (".md", ".html", "_layers.csv", ".json"):
            self.assertTrue(
                (
                    self.logs
                    / "run_tp4"
                    / "attribution"
                    / f"compare_vs_run_tp2{suffix}"
                ).is_file()
            )
        self.assertEqual(len(data["downloads"]), 5)

    def test_compares_two_runs_of_the_same_tp_as_an_ab_change(self) -> None:
        self.make_run("run_a", 2)
        self.make_run("run_b", 2, late_attention=5.0)

        payload, report = server.compare_two_runs(
            {"base_run": "run_a", "target_run": "run_b"}
        )

        comparison = payload["comparison"]
        self.assertEqual(comparison["mode"], "same_gpus")
        decode = comparison["phases"]["decode"]
        self.assertAlmostEqual(decode["change"]["attention"], 5.0)
        self.assertEqual([row["label"] for row in decode["layers"]], ["L0"])
        self.assertEqual(report.name, "compare_vs_run_a.md")
        text = report.read_text(encoding="utf-8")
        self.assertIn("# TP2 (A) vs TP2 (B)", text)
        self.assertIn("### Decoder layers vs outside them", text)
        self.assertIn("#### Time per layer (µs per generated token", text)
        self.assertIn("### Kernels with the largest change", text)
        self.assertNotIn("layers", payload["runs"][0]["phases"]["decode"])

    def test_agent_and_server_resolve_the_same_run(self) -> None:
        run = self.make_run("run_tp2", 2)
        for name in (run.name, str(run), f" {run.name} "):
            self.assertEqual(server.resolve_run_dir(name), run)
            trace = agent_analysis.resolve_latest_trace({"run_dir": name})
            self.assertEqual(Path(trace["run_dir"]), run)
        with patch.object(
            artifacts,
            "get_run_state_snapshot",
            return_value={"run_dir": None, "started_at": "starting"},
        ):
            with self.assertRaisesRegex(ValueError, "refusing.*previous run"):
                server.resolve_run_dir(None)

    def test_rejects_runs_outside_logs_and_bad_arguments(self) -> None:
        self.make_run("run_tp2", 2)
        for run_dir in ("../", "/etc", str(self.logs), "missing"):
            with self.assertRaises(ValueError):
                server.analyze_layer_overlap({"run_dir": run_dir})
        for args in ({"num_layers": 0}, {"num_layers": True}, {"refresh": "yes"}):
            with self.assertRaises(ValueError):
                server.analyze_layer_overlap({"run_dir": "run_tp2", **args})
        for args in (
            {"base_run": "run_tp2", "target_run": "run_tp2"},
            {"base_run": "run_tp2"},
        ):
            with self.assertRaises(ValueError):
                server.compare_runs(args)

    def test_log_reads_are_bounded(self) -> None:
        run_dir = self.make_run("run_tp2", 2)
        lines = [
            f"line {index} {'ERROR boom' if index % 100 == 0 else 'ok'}"
            for index in range(5000)
        ]
        (run_dir / "vllm_deploy.log").write_text("\n".join(lines))
        with self.current_run(run_dir):
            tail = server.read_log_tail(
                {"file_name": "vllm_deploy.log", "max_chars": 1000}
            )
            errors = server.read_log_tail(
                {"file_name": "vllm_deploy.log", "contains": "error"}
            )
            viewed = artifacts.read_current_log_file("vllm_deploy.log", max_bytes=2000)
        self.assertTrue(tail["truncated"])
        self.assertTrue(tail["content"].startswith("line "))
        self.assertTrue(tail["content"].endswith("line 4999 ok"))
        self.assertLessEqual(len(tail["content"]), 1000)
        self.assertEqual(errors["matched_lines"], 50)
        self.assertNotIn(" ok", errors["content"])
        self.assertTrue(viewed["truncated"])
        self.assertTrue(viewed["content"].startswith("line "))
        self.assertLessEqual(len(viewed["content"]), 2000)

    def test_log_tails_start_at_a_whole_line(self) -> None:
        run_dir = self.make_run("run_tp2", 2)
        (run_dir / "vllm_deploy.log").write_bytes("αβ\nline 1\nline 2\n".encode())
        with self.current_run(run_dir):
            reads = {
                window: artifacts.read_current_log_file(
                    "vllm_deploy.log", max_bytes=len(window.encode())
                )
                for window in (
                    "line 1\nline 2\n",
                    "ne 1\nline 2\n",
                    "β\nline 1\nline 2\n",
                )
            }
        # The last window starts inside the two-byte "β".
        self.assertEqual(
            [(read["content"], read["start_offset"]) for read in reads.values()],
            [("line 1\nline 2\n", 5), ("line 2\n", 12), ("line 1\nline 2\n", 5)],
        )

    def test_cli_accepts_the_run_directory(self) -> None:
        run_dir = self.make_run("run_tp2", 2)
        results = []
        for target in (run_dir, run_dir / "vllm-profile"):
            out = self.logs / f"cli_{len(results)}"
            with contextlib.redirect_stdout(io.StringIO()):
                attribution.main(["analyze", str(target), "--out", str(out)])
            data = json.loads((out / "attribution.json").read_text(encoding="utf-8"))
            results.append(data)
        self.assertEqual(results[0]["meta"]["timeline"], "raw")
        self.assertEqual(results[0]["phases"], results[1]["phases"])

    def test_attribution_file_only_serves_regular_report_files(self) -> None:
        run_dir = self.make_run("run_tp2", 2)
        server.analyze_layer_overlap({"run_dir": "run_tp2"})
        report = server.attribution_file("run_tp2", "attribution_report.md")
        self.assertEqual(
            report, (run_dir / "attribution" / "attribution_report.md").resolve()
        )
        has_link = False
        try:
            (run_dir / "attribution" / "link.md").symlink_to(run_dir / "config.json")
            has_link = True
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
        for name in (
            "../config.json",
            "notes.py",
            ".hidden.md",
            *(("link.md",) if has_link else ()),
            "missing.md",
            None,
        ):
            with self.assertRaises(ValueError):
                server.attribution_file("run_tp2", name)
        with self.assertRaises(ValueError):
            server.attribution_file(None, "attribution_report.md")

    def test_lists_runs_with_model_and_rank_traces(self) -> None:
        self.make_run("run_tp2", 2)
        runs = server.list_profile_runs({})["runs"]
        self.assertEqual(
            runs,
            [
                {
                    "run_dir": "run_tp2",
                    "model": "org/tiny",
                    "tensor_parallel": 2,
                    "parallel": "TP2",
                    "gpus": 2,
                    "concurrency": None,
                    "tpot_ms": None,
                    "output_tok_s": None,
                    "rank_traces": 2,
                    "has_layer_report": False,
                }
            ],
        )

    def test_report_falls_back_to_rules_when_the_agent_is_locked(self) -> None:
        self.make_run("run_a", 2)
        self.make_run("run_b", 2, late_attention=5.0)
        runtime = VAPAgentRuntime()
        with (
            patch.object(server, "get_agent_runtime", return_value=runtime),
            patch.dict("os.environ", {"VAP_LLM_SUBSCRIPTION_KEY": ""}),
        ):
            events = list(
                server.report_stream(
                    {"base_run": "run_a", "target_run": "run_b", "language": "zh"}
                )
            )
            again = list(
                server.report_stream(
                    {"base_run": "run_a", "target_run": "run_b", "language": "zh"}
                )
            )
        kinds = [event["type"] for event in events]
        self.assertEqual(kinds[:2], ["status", "data"])
        self.assertIn("notice", kinds)
        notes = events[1]["notes"]
        self.assertEqual(
            notes["labels"], {"what": "这张图表示", "reading": "当前数值说明"}
        )
        for key in ("bridge", "compute", "communication", "timeline", "layers"):
            self.assertTrue(notes[key]["what"], key)
        self.assertIn("ms", notes["bridge"]["reading"][0])
        timeline = events[1]["comparison"]["phases"]["decode"]["timeline"]
        for side in ("a", "b"):
            self.assertEqual(len(timeline[side]["ranks"]), 2)
            spans = timeline[side]["ranks"][0]["spans"]
            self.assertEqual(spans[0][0], 0.0)
            self.assertAlmostEqual(spans[-1][1], timeline[side]["window_us"], delta=0.1)
        report = events[-1]
        self.assertEqual(
            (report["type"], report["source"], report["cached"]),
            ("report", "rules", False),
        )
        self.assertIn("不判断快慢", report["conclusion"])
        self.assertEqual(events[1]["conclusion"], report["conclusion"])
        self.assertTrue(again[-1]["cached"])
        names = [item["download_url"].rsplit("=", 1)[1] for item in report["downloads"]]
        self.assertEqual(
            names[:2],
            ["report_zh_compare_vs_run_a.md", "report_zh_compare_vs_run_a.html"],
        )
        text = (self.logs / "run_b" / "attribution" / names[0]).read_text(
            encoding="utf-8"
        )
        for heading in (
            "## 结论",
            "## 关键指标",
            "## 单卡计算开销",
            "## 通信模式开销",
            "## 优化建议",
            "# 附录：完整数据",
            "#### Time per layer",
        ):
            self.assertIn(heading, text)

    def test_report_streams_the_agent_narrative_and_keeps_the_template(self) -> None:
        self.make_run("run_a", 2)
        self.make_run("run_b", 2, late_attention=5.0)
        reply = "## Conclusion\n\n- B is slower: attention +5 µs per step.\n\n## Key metrics\n\n| x |\n"

        class FakeRuntime:
            prompts: list[tuple[str, str]] = []

            def status(self) -> dict:
                return {"unlocked": True}

            def stream_completion(self, system, user, purpose, max_tokens=None):
                self.prompts.append((system, user))
                yield from (reply[:20], reply[20:])

        fake = FakeRuntime()
        with patch.object(server, "get_agent_runtime", return_value=fake):
            events = list(
                server.report_stream(
                    {"base_run": "run_a", "target_run": "run_b", "language": "en"}
                )
            )
        deltas = "".join(
            event["content"] for event in events if event["type"] == "delta"
        )
        self.assertEqual(deltas, reply)
        report = events[-1]
        self.assertEqual(report["source"], "agent")
        self.assertIn("no speed verdict", report["conclusion"])
        self.assertNotIn("B is slower", report["narrative"])
        self.assertIn("| x |", report["narrative"])
        system, user = fake.prompts[0]
        self.assertIn("## Recommendations", system)
        self.assertIn('"mode":"same_gpus"', user)

        reply = "Sorry, I cannot help."
        with patch.object(server, "get_agent_runtime", return_value=fake):
            events = list(
                server.report_stream(
                    {
                        "base_run": "run_a",
                        "target_run": "run_b",
                        "language": "en",
                        "refresh": True,
                    }
                )
            )
        self.assertEqual(events[-1]["source"], "rules")
        self.assertIn(
            "did not follow the template",
            " ".join(e.get("message", "") for e in events),
        )

    def test_kernel_note_explains_raw_communication_kernel_time(self) -> None:
        data = {"a": {"parallel": "TP4"}, "b": {"parallel": "TP2×PP2"}}
        phase = {
            "kernels": [
                {"kind": "comm", "name": "nccl", "a_us": 10000.0, "b_us": 20000.0},
                {"kind": "gemm", "name": "gemm", "a_us": 9000.0, "b_us": 15000.0},
            ],
            "pillars": {
                "a": {"communication": 10000.0, "pipeline": 0.0},
                "b": {"communication": 4000.0, "pipeline": 4000.0},
            },
        }
        for row in phase["kernels"]:
            row["change_us"] = row["b_us"] - row["a_us"]
        reading = analysis_report._kernel_notes(data, phase, zh=False)["reading"]
        # A's communication kernels are all exposed; B's receive kernels start
        # early and wait while the GPU computes.
        self.assertEqual(len(reading), 2)
        self.assertIn(
            "B (TP2×PP2)'s communication kernels run 20.00 ms in total, but "
            "communication and pipeline wait take only 8.00 ms",
            reading[1],
        )

    def test_report_rejects_unknown_languages(self) -> None:
        with self.assertRaises(ValueError):
            next(
                server.report_stream(
                    {"base_run": "a", "target_run": "b", "language": "fr"}
                )
            )

    def test_agent_exposes_the_tools_and_prompt_rule(self) -> None:
        runtime = VAPAgentRuntime()
        agent_tools.register_vap_agent_tools(runtime)
        safety = {tool["name"]: tool["safety"] for tool in runtime.status()["tools"]}
        self.assertEqual(safety["analyze_layer_overlap"], "safe")
        self.assertEqual(safety["list_profile_runs"], "read_only")
        self.assertEqual(safety["compare_runs"], "safe")
        self.assertIn("call analyze_layer_overlap", runtime._system_prompt())


if __name__ == "__main__":
    unittest.main()
