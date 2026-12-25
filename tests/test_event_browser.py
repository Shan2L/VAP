"""Rank-local event indexing and evidence provenance."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vap.server import analysis, events


def span(cat, name, ts, dur, tid=2, **args):
    return dict(ph="X", cat=cat, name=name, pid=1, tid=tid, ts=ts, dur=dur, args=args)


class EventBrowserTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.addCleanup(self.clear_indexes)
        self.logs = Path(root.name)
        self.enterContext(patch.object(analysis.settings, "LOGS_DIR", self.logs))
        profile = self.logs / "trial" / "vllm-profile"
        profile.mkdir(parents=True)
        self.path = profile / "dp0_pp0_tp0_dcp0_ep0_rank0.1700.pt.trace.json"
        self.records = [
            span("cpu_op", "aten::matmul", 0, 7, **{"External id": 5}),
            span(
                "cuda_runtime",
                "hipLaunchKernel",
                2,
                1,
                correlation=0,
                **{"External id": 5},
            ),
            span("kernel", "before", 5, 3, stream=9),
            span("kernel", "gemm", 8, 2, stream=9, correlation=0),
            span("kernel", "other stream", 9, 1, stream=7),
            span("kernel", "after", 13, 2, stream=9),
        ]
        self.save()

    def clear_indexes(self):
        with events._LOCK:
            while events._CACHE:
                events._CACHE.popitem()[1].close()

    def save(self):
        self.path.write_text(json.dumps(dict(traceEvents=self.records)))
        self.version = analysis.trace_version(analysis.trace_signature([self.path]))

    def query(self, **options):
        return events.query_events(
            dict(run="trial", file_index=0, version=self.version) | options
        )

    def test_small_trace_same_stat_rewrite_invalidates_index(self):
        self.assertEqual(self.query(event_id=3)["detail"]["gpu"]["name"], "gemm")
        old_stat, old_version = self.path.stat(), self.version
        self.records[3]["name"] = "copy"
        real_stat = Path.stat

        def frozen_trace_stat(path, *args, **kwargs):
            if path == self.path:
                return old_stat
            return real_stat(path, *args, **kwargs)

        with patch.object(Path, "stat", frozen_trace_stat):
            self.save()
            self.assertNotEqual(self.version, old_version)
            self.assertEqual(self.query(event_id=3)["detail"]["gpu"]["name"], "copy")

    def test_same_stream_neighbor_and_cpu_external_id(self):
        d = self.query(event_id=3)["detail"]
        self.assertEqual(d["cpu_match"], "external_id")
        self.assertEqual(d["cpu"]["name"], "aten::matmul")
        self.assertEqual(d["launch"]["event_id"], 1)
        self.assertEqual(d["fanout"], 1)
        self.assertEqual(d["previous"]["event_id"], 2)
        self.assertEqual(d["next"]["event_id"], 5)
        self.assertEqual(
            [e["event_id"] for e in self.query(window_us=[8, 10])["rows"]], [3, 4]
        )
        self.assertEqual(len(self.query(search="GeMm", stream="9")["rows"]), 1)
        self.assertEqual(self.query(search="%")["rows"], [])

    def test_same_launch_many_kernels_and_annotation_only(self):
        self.records[0] = span("user_annotation", "step", 0, 6)
        self.records[1] = span("hip_runtime", "hipGraphLaunch", 2, 2, correlation=0)
        self.records += [
            span("kernel", "child", 20 + i, 1, correlation=0) for i in range(35)
        ]
        self.save()
        page = self.query(corr="0")
        self.assertEqual(page["detail"]["cpu_match"], "contained")
        self.assertEqual(page["detail"]["cpu"]["kind"], "user_annotation")
        self.assertEqual(page["detail"]["fanout"], 36)
        self.assertTrue(page["more"])
        self.assertEqual(len(page["rows"]), 32)
        self.assertEqual(len(self.query(corr="0", offset=32)["rows"]), 4)
        selected = self.query(corr="0", event_id=40)
        self.assertEqual(selected["offset"], 32)
        self.assertEqual(selected["rows"][-1]["event_id"], 40)
        self.assertIsNone(self.query(event_id=2)["detail"]["launch"])

    def test_duplicate_ids_and_thread_mismatch_do_not_guess(self):
        self.records.append(self.records[1])
        self.save()
        d = self.query(event_id=3)["detail"]
        self.assertEqual(d["launch_match"], "ambiguous")
        self.assertIsNone(d["launch"])
        self.records[-1] = self.records[0]
        self.save()
        self.assertEqual(
            self.query(event_id=3)["detail"]["cpu_match"], "ambiguous_external"
        )
        self.records.pop()
        self.records[0]["tid"] = 99
        self.save()
        self.assertIsNone(self.query(event_id=3)["detail"]["cpu"])

    def test_change_invalidates_event_ids_and_version(self):
        self.query(event_id=3)
        self.path.write_text('{"traceEvents":[]}')
        with self.assertRaisesRegex(RuntimeError, "Trace changed"):
            self.query(event_id=3)
        self.records[3]["name"] = "replacement"
        self.save()
        self.assertEqual(self.query(event_id=3)["detail"]["gpu"]["name"], "replacement")

    def test_invalid_windows_sources_and_non_gpu_ids(self):
        for opts in (
            {"file_index": 1},
            {"file_index": True},
            {"event_id": 0},
            {"event_id": -1},
            {"window_us": [2, 1]},
            {"window_us": [0, float("inf")]},
            {"run": "../unknown"},
            {"offset": -1},
            {"search": "x" * 257},
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.query(**opts)
        outside = self.logs / "outside.json"
        self.path.rename(outside)
        try:
            self.path.symlink_to(outside)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege unavailable")
            raise
        with self.assertRaisesRegex(ValueError, "outside"):
            self.query()
