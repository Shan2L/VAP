"""Local counterfactuals on matched TP collectives."""

import unittest
from unittest.mock import patch

from test_diagnostics import example, gpu, observe
from vap.analysis import diagnostics as diag
from vap.analysis import tuning_evidence as te
from vap.analysis.impact import simulate


def chain(extra=25, shift=0):
    steps = example(extra, shift)
    for i, s in enumerate(steps):
        s.start -= 10
        s.kernels.insert(0, gpu(s.start, s.start + 10, "comm", "all_reduce", 100 + i))
    return steps


def run_scan(*samples):
    scan = diag.StepDiagnostics()
    for steps in samples:
        observe(scan, steps)
    return scan.summary()


class BarrierTests(unittest.TestCase):
    def test_clock_offsets_and_denominator(self):
        a = run_scan(chain(), chain(0))
        b = run_scan(chain(shift=123456), chain(0, -123456))
        self.assertEqual(a["impact"], b["impact"])
        row = a["impact"]["items"][0]
        self.assertEqual(row["paired_us"], 12.5)
        self.assertEqual(row["step_pct"], round(1250 / 110, 5))
        self.assertEqual(row["supported_steps"], 1)
        self.assertEqual(row["sampled_steps"], 2)
        self.assertEqual(row["rank_mean_us"], [[0, 20.0], [1, 32.5]])
        self.assertEqual(row["example"]["details"]["events"][1][1], 12)
        self.assertIn("12.5 us/step", diag.impact_brief(a)[0])
        self.assertEqual(
            next(x for x in a["items"] if x["kind"] == "predecessor")["details"][
                "impact"
            ]["slot"]["paired_us"],
            12.5,
        )

    def test_silent_position_included_without_wait_signal(self):
        a = run_scan(chain(7))
        self.assertFalse(any(x["kind"] == "predecessor" for x in a["items"]))
        self.assertEqual(a["impact"]["items"][0]["paired_us"], 7)

    def test_unknown_coverage_is_not_zero_effect(self):
        for reason in ("no_anchor", "broken_chain", "overlap"):
            s = chain()
            if reason == "no_anchor":
                s = example()
            elif reason == "broken_chain":
                s[0].kernels[0].stream = 2
            else:
                s[1].kernels.insert(2, gpu(2, 3, "gemm", "other", 44, stream=5))
            a = run_scan(s)
            self.assertFalse(a["impact"]["items"])
            slot = next(x for x in a["items"] if x["kind"] == "predecessor")["details"][
                "impact"
            ]["slot"]
            self.assertEqual(slot["skipped"], {reason: 1})
            self.assertIsNone(slot["paired_us"])

    def test_unmatched_step_counts_in_step_time(self):
        missing = chain()
        missing[0].kernels.pop()
        a = run_scan(chain(), missing)
        x = a["impact"]["items"][0]
        self.assertEqual(x["step_us"], 110)
        self.assertEqual(x["paired_us"], 12.5)
        self.assertEqual(x["sampled_steps"], 1)

    def test_limiter_change_and_absorbed_tail(self):
        rule = diag.RULES["predecessor"]
        self.assertEqual(simulate([35, 40], [15, 10], [10, 40], rule), (30, 5, 5, 5))
        self.assertEqual(simulate([55, 40], [10, 20], [10, 40], rule), (30, 0, 0, 0))
        self.assertEqual(simulate([35, 40], [10, 20], [10, 40], rule), (30, 5, 0, 0))
        # Both outliers shift in one counterfactual and are never added together.
        self.assertEqual(
            simulate([2, 2, 15, 14], [15, 15, 2, 3], [2, 2, 15, 14], rule),
            (13, 13, 13, 13),
        )

    def test_per_slot_minimum_before_summing(self):
        s1 = chain()
        s2 = chain()
        s1[1].kernels[-1].end += 25
        s1[1].end += 5
        s2[0].kernels[0].end -= 5
        x = run_scan(s1, s2)["impact"]["items"][0]
        self.assertEqual(x["previous_us"], 22.5)
        self.assertEqual(x["current_us"], 12.5)
        self.assertEqual(x["paired_us"], 10)


class SettingsTests(unittest.TestCase):
    def test_associate_only_complete_comparable_settings(self):
        x = {"rank_mean_us": [[0, 2], [1, 15]]}
        peers = [
            dict(rank=i, source="linked", params={"XBLOCK": v})
            for i, v in enumerate([1024, 512])
        ]
        t = dict(members=peers, changed=["XBLOCK"])
        groups = te.association(x, t)
        self.assertEqual(groups["spread_us"], 13)
        self.assertEqual(groups["groups"][1]["ranks"], [1])
        peers[1]["params"] = {"XBLOCK": 1024}
        self.assertEqual(te.association(x, t)["status"], "same_settings")
        peers[1]["params"]["num_warps"] = 8
        self.assertEqual(te.association(x, t)["status"], "unresolved")
        peers[1]["params"] = {"XBLOCK": 512}
        peers[1]["source"] = "metadata_only"
        self.assertEqual(te.association(x, t)["status"], "unresolved")
        self.assertEqual(te.association(x, None)["status"], "trace_only")

    def test_refresh_invalidates_stale_config_on_cache_hit(self):
        name = "triton_poi_fused_add_2"
        row = run_scan(chain())["impact"]["items"][0]
        row["kernel"] = name + ".kd"
        phase = {"diagnostics": {"impact": {"items": [row]}}}
        result = dict(
            meta=dict(trace_signature=[], topology={"dp": 1}), phases={"decode": phase}
        )
        workers = [
            dict(
                rank=i,
                dp=0,
                kernels={
                    name: [
                        dict(sha256=str(i) * 64, source="linked", params={"XBLOCK": v})
                    ]
                },
            )
            for i, v in enumerate([1024, 512])
        ]
        with patch.object(te, "read", return_value=workers):
            te.refresh_impact(None, result)
            self.assertEqual(row["tuning"]["status"], "different_settings")
            result["meta"]["topology"]["dp"] = 2
            te.refresh_impact(None, result)
            self.assertEqual(row["tuning"], {"status": "unresolved"})
        with patch.object(te, "read", return_value=[]):
            te.refresh_impact(None, result)
            self.assertEqual(row["tuning"], {"status": "trace_only"})
