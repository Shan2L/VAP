"""Single-run breakdown and windowed kernel lanes on small synthetic traces."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_trace_attribution import rank_trace, step_kernels, write_traces
from vap.analysis import attribution as ta
from vap.server import analysis as api
from vap.server import events, library, settings


class BreakdownTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.logs = Path(tmp.name)
        self.enterContext(patch.object(settings, "LOGS_DIR", self.logs))

    def profile(self, name):
        folder = self.logs / name / "vllm-profile"
        folder.mkdir(parents=True)
        return folder

    def test_annotated_run_matches_the_attribution_totals(self):
        write_traces(
            self.profile("one"), [rank_trace(i, step_kernels()) for i in range(2)]
        )
        payload, _ = api.analyze_run(dict(run_dir="one", num_layers=1, workspace=True))
        data = payload["comparison"]["phases"]["decode"]["breakdown"]
        self.assertEqual(data["unit"], "step")
        self.assertEqual(set(data["values"]), set(ta.CATEGORIES))
        total = payload["phases"]["decode"]["metrics"]["total_us"]
        self.assertAlmostEqual(sum(data["values"].values()), total, places=1)
        layers = sum(sum(row["values"].values()) for row in data["layers"])
        self.assertAlmostEqual(layers, total, places=1)
        times = [row["us"] for row in data["kernels"]]
        self.assertEqual(times, sorted(times, reverse=True))
        self.assertEqual(data["omitted_us"], 0)

    def test_trace_without_step_markers_averages_ranks(self):
        folder = self.profile("raw")
        for rank, dur in ((0, 10), (1, 30)):
            rows = [("Cijk_gemm", 0, dur), ("rms_norm", 50, 50)]
            trace = [
                dict(name=n, ph="X", cat="kernel", ts=t, dur=d, args={"stream": 1})
                for n, t, d in rows
            ]
            (folder / f"rank{rank}.pt.trace.json").write_text(
                json.dumps({"traceEvents": trace})
            )
        (self.logs / "raw" / "trace-import.json").write_text(
            json.dumps(dict(name="raw", layers=0, annotated=False))
        )
        payload = library.layers(dict(run_dir="raw", workspace=True))
        data = payload["comparison"]["phases"]["source"]["breakdown"]
        self.assertEqual(data["unit"], "trace")
        self.assertEqual(data["values"]["gemm"], 20)
        self.assertEqual(data["values"]["other"], 50)
        self.assertEqual(data["values"]["idle"], 30)
        self.assertEqual(
            [(r["kind"], r["us"], r["calls"]) for r in data["kernels"]],
            [("other", 50, 1), ("gemm", 20, 1)],
        )

        def lanes(window, **extra):
            return events.query_events(
                dict(
                    run="raw",
                    file_index=0,
                    version=payload["trace_versions"]["b"],
                    view="lanes",
                    window_us=window,
                    **extra,
                )
            )

        result = lanes([5, 60])
        self.assertEqual(result["total"], 2)
        named = {result["names"][i][0]: us for i, _, us in result["kernels"]}
        self.assertEqual(named, {"rms_norm": 10, "Cijk_gemm": 5})
        event = next(e for e in result["events"] if e[0] == 0)
        self.assertEqual(event[2:], ["1", -5, 10])
        self.assertEqual(result["names"][event[1]], ["Cijk_gemm", "gemm"])
        with patch.object(events, "_MAX_LANE_EVENTS", 1):
            limited = lanes([0, 100])
        self.assertEqual((len(limited["events"]), limited["total"]), (1, 2))
        self.assertEqual(len(limited["kernels"]), 2)
        for window in (None, [5, 5], ["a", 2]):
            with self.assertRaises(ValueError):
                lanes(window)


if __name__ == "__main__":
    unittest.main()
