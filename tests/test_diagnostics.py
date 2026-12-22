"""Regression cases for retained-step screening and source event links."""

import json
import tempfile
import unittest
from pathlib import Path

from test_trace_attribution import rank_trace, write_traces
from vap.analysis import attribution as ta
from vap.analysis.diagnostics import StepDiagnostics


def gpu(start, end, kind, name, event_id, stream=1):
    return ta.Kernel(
        start, end, kind, name, event_id, stream=stream, dim="tp", event_id=event_id
    )


def example(extra=25, shift=0):
    return [
        ta.Step(
            "decode",
            0,
            100,
            True,
            [gpu(0, 20, "gemm", "tile", 1), gpu(20, 80, "comm", "all_reduce", 2)],
        ),
        ta.Step(
            "decode",
            shift,
            shift + 100,
            True,
            [
                gpu(shift, shift + 20 + extra, "gemm", "tile", 11),
                gpu(shift + 20 + extra, shift + 80, "comm", "all_reduce", 12),
            ],
        ),
    ]


def observe(scan, steps, topology=None):
    top = topology or ta.Topology(tp=len(steps))
    ranks = [
        ta.RankTrace(i, Path(str(i)), None, step.kernels, [step], 0)
        for i, step in enumerate(steps)
    ]
    _, records, _ = ta.match_collectives(steps, ranks, top, capture_members=True)
    totals = {
        i: sum(k.duration for k in step.kernels if k.kind in ta.HIDING)
        for i, step in enumerate(steps)
    }
    scan.observe(steps, ranks, top, records, totals, ta.HIDING)


class DiagnosticTests(unittest.TestCase):
    def test_records_exact_events_and_keeps_wait_separate_from_predecessor(self):
        scan = StepDiagnostics()
        for i in range(4):
            observe(scan, example(25, shift=i * 10000))
        out = scan.summary()
        signals = {x["kind"]: x for x in out["items"]}
        self.assertEqual(set(signals), {"wait", "compute", "predecessor", "exposed"})
        for item in signals.values():
            self.assertEqual(item["hits"], 4)
            self.assertTrue(item["repeated"])
        self.assertEqual(signals["wait"]["source"]["rank"], 0)
        self.assertEqual(signals["wait"]["related"]["rank"], 1)
        self.assertEqual(signals["wait"]["metric_us"], 25)
        self.assertEqual(signals["predecessor"]["source"]["event_id"], 11)
        self.assertEqual(signals["predecessor"]["related"]["event_id"], 12)
        self.assertEqual(signals["compute"]["details"]["peer_median_us"], 20)
        self.assertEqual(signals["exposed"]["metric_us"], 60)
        self.assertEqual(
            signals["predecessor"]["details"]["predecessors"], [[0, 1, 20], [1, 11, 45]]
        )
        json.dumps(out, allow_nan=False)

    def test_shortlist_is_bounded_and_preserves_less_frequent_items(self):
        scan = StepDiagnostics()
        steps = example()
        for i in range(5):
            for r, step in enumerate(steps):
                step.kernels.append(
                    gpu(
                        30,
                        65 - r * 25,
                        "comm",
                        "all_reduce",
                        20 + 2 * i + r,
                        stream=i + 2,
                    )
                )
        observe(scan, steps)
        data = scan.summary()
        self.assertEqual(data["counts"]["wait"], 6)
        self.assertEqual(len([r for r in data["additional"] if r["kind"] == "wait"]), 3)
        self.assertEqual(len(data["items"]) + len(data["additional"]), data["total"])

    def test_two_slow_peers_are_not_mistaken_for_a_single_straggler(self):
        for extra in (25, 24):
            scan = StepDiagnostics()
            steps = example(25) + example(extra)
            observe(scan, steps)
            items = {r["kind"]: r for r in scan.summary()["items"]}
            for kind in ("compute", "predecessor"):
                self.assertEqual(items[kind]["details"]["flagged_ranks"], [1, 3])
                self.assertEqual(items[kind]["details"]["peer_median_us"], 20)

    def test_spike_only_counts_once_and_does_not_become_repeated(self):
        scan = StepDiagnostics()
        for extra in (0, 0, 0, 25, 0, 0):
            observe(scan, example(extra))
        items = {x["kind"]: x for x in scan.summary()["items"]}
        self.assertEqual(items["wait"]["step"], 4)
        self.assertEqual(items["wait"]["hits"], 1)
        self.assertFalse(items["wait"]["repeated"])
        self.assertEqual(items["exposed"]["hits"], 6)

    def test_no_unmatched_wait_or_unsupported_predecessor(self):
        for change in ("stream", "name", "missing", "unknown"):
            group = example()
            if change == "name":
                group[0].kernels[0].name = "different"
            elif change == "stream":
                group[0].kernels[0].stream = 7
            elif change == "unknown":
                group[0].kernels[0].stream = group[0].kernels[1].stream = None
            else:
                group[0].kernels.pop()
            scan = StepDiagnostics()
            observe(scan, group)
            kinds = {r["kind"] for r in scan.summary()["items"]}
            self.assertNotIn("predecessor", kinds)
            if change == "missing":
                self.assertNotIn("wait", kinds)
                self.assertNotIn("exposed", kinds)

    def test_overlap_union_and_suppression(self):
        for hidden in (False, True):
            steps = example(0)
            for step in steps:
                step.kernels.append(gpu(30, 70, "comm", "all_reduce", 99, stream=2))
                if hidden:
                    step.kernels.append(
                        gpu(30, 70, "attention", "attention", 100, stream=3)
                    )
            scan = StepDiagnostics()
            observe(scan, steps)
            items = scan.summary()["items"]
            if hidden:
                self.assertFalse(items)
            else:
                self.assertEqual(len(items), 1)
                self.assertEqual(items[0]["metric_us"], 60)

    def test_pipeline_stages_not_compared(self):
        stages = example(0) + example(0)
        for step in stages[2:]:
            step.kernels[0].end = 50
            step.kernels[1].start = 50
        scan = StepDiagnostics()
        observe(scan, stages, ta.Topology(tp=2, pp=2))
        self.assertNotIn("compute", {r["kind"] for r in scan.summary()["items"]})

    def test_reports_and_comparison_use_trace_event_ordinals(self):
        traces = [
            rank_trace(
                i,
                [
                    (0, 20 + delay, "kernel_unified_attention_2d"),
                    (20 + delay, 80, "ncclDevKernel_Generic_4"),
                    (80, 100, "rms_norm_kernel"),
                ],
                steps=5,
            )
            for i, delay in enumerate((0, 25))
        ]
        with tempfile.TemporaryDirectory() as root:
            result = ta.analyze(
                write_traces(Path(root), traces), ta.Layout(1), ta.Topology(tp=2)
            )
        report = result["phases"]["decode"]["diagnostics"]
        self.assertEqual(report["steps"], 4)
        for item in report["items"]:
            event = item["source"]
            raw = traces[event["rank"]]["traceEvents"][event["event_id"]]
            self.assertEqual(event["name"], raw["name"])
        self.assertIn("collective duration spread", ta.render_analysis_markdown(result))
        pair = ta.compare(result, result)
        self.assertIn("screening signals", ta.render_compare_markdown(pair))
        details = ta.compare_summary(pair, include_timeline=True)["phases"]["decode"][
            "diagnostics"
        ]
        self.assertEqual(details["a"], report)
        self.assertEqual(details["b"], report)
        self.assertTrue(ta.compare_summary(pair)["phases"]["decode"]["screening"]["a"])
