"""End-to-end workspace contract on small synthetic, per-rank traces."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_trace_attribution import rank_trace, step_kernels, write_traces
from vap.analysis import attribution as ta
from vap.server import analysis as api


class WorkspaceTests(unittest.TestCase):
    def test_peer_context_is_same_stream_and_clock_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = write_traces(
                Path(tmp),
                [
                    rank_trace(
                        0, step_kernels(), extra_stream=[(56, 59, "unrelated_work")]
                    ),
                    rank_trace(1, step_kernels(late_attention=5.0)),
                ],
            )
            result = ta.analyze(files, ta.Layout(1), ta.Topology(tp=2))
        timeline = result["phases"]["decode"]["token_timeline"]
        peer = timeline["peers"][0]
        self.assertGreater(timeline["matched_total"], 0)
        self.assertEqual(peer["match"], "inferred")
        self.assertEqual([k["rank"] for k in peer["members"]], [0, 1])
        self.assertEqual([k["excess_us"] for k in peer["members"]], [5, 0])
        self.assertIn("attention", peer["members"][0]["previous"])
        self.assertEqual(peer["members"][0]["gap_us"], 0)
        self.assertIsNotNone(peer["members"][0]["correlation"])
        json.dumps(peer, allow_nan=False)

    def test_only_workspace_expands_timeline(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(api.settings, "LOGS_DIR", Path(tmp)),
        ):
            for name in ("left", "right"):
                profile = Path(tmp) / name / "vllm-profile"
                profile.mkdir(parents=True)
                write_traces(
                    profile,
                    [rank_trace(0, step_kernels()), rank_trace(1, step_kernels())],
                )
            args = dict(base_run="left", target_run="right", num_layers=1)
            compact, _ = api.compare_two_runs(args)
            self.assertNotIn("timeline", compact["comparison"]["phases"]["decode"])
            detail, _ = api.compare_two_runs(args, workspace=True)
            self.assertIn("model", detail["comparison_issues"])
            self.assertEqual(detail["clock_sources"], {"a": "raw", "b": "raw"})
            self.assertTrue(all(r["cached"] for r in detail["runs"]))
            self.assertTrue(
                detail["comparison"]["phases"]["decode"]["timeline"]["a"]["peers"]
            )

    def test_single_workspace_accepts_one_run_without_a_baseline(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(api.settings, "LOGS_DIR", Path(tmp)),
        ):
            profile = Path(tmp) / "one" / "vllm-profile"
            profile.mkdir(parents=True)
            write_traces(profile, [rank_trace(i, step_kernels()) for i in range(2)])
            args = dict(run_dir="one", num_layers=1)
            compact, _ = api.analyze_run(args)
            self.assertNotIn("comparison", compact)
            single, _ = api.analyze_run(dict(args, workspace=True))
            self.assertTrue(single["single"])
            self.assertEqual(single["clock_sources"], {"b": "raw"})
            self.assertEqual(single["comparison"]["b"]["run"], "one")
            self.assertNotIn("a", single["comparison"])
            self.assertEqual(set(single["trace_versions"]), {"b"})
            p = single["comparison"]["phases"]["decode"]
            self.assertEqual(set(p["timeline"]), {"b"})
            self.assertEqual(len(p["ranks"]["b"]), 2)
            self.assertTrue(p["timeline"]["b"]["critical"]["edges"])
            self.assertEqual(p["steps"]["b"], p["diagnostics"]["b"]["steps"])

    def test_unpaired_kernel_does_not_create_an_event(self):
        k = ta.Kernel(10, 25, "comm", "nccl", 0, stream=3, dim="tp")
        steps = [ta.Step("step", 0, 50, True, [k]), ta.Step("step", 0, 50, True, [])]
        ranks = [ta.RankTrace(i, Path(str(i)), None, [], [], 0) for i in range(2)]
        _, records, _ = ta.match_collectives(
            steps, ranks, ta.Topology(tp=2), capture_members=True
        )
        self.assertEqual(records, [])
