"""Representative GPU path and raw A/B accounting."""

import unittest
from types import SimpleNamespace

from test_diagnostics import gpu
from vap.analysis import critical
from vap.analysis.attribution import Step


def sample(shift=0, extra_stream=False):
    a = [gpu(0, 8, "gemm", "tile", 1), gpu(9, 20, "comm", "AR", 2)]
    b = [
        gpu(shift, shift + 13, "gemm", "tile", 3),
        gpu(shift + 14, shift + 20, "comm", "AR", 4),
    ]
    joins = [dict(dim="tp", ordinal=1, op="all_reduce", members=[(0, a[1]), (1, b[1])])]
    if extra_stream:
        a.append(gpu(10, 26, "other", "async", 5, stream=2))
    return (
        [Step("decode", 0, 30, True, a), Step("decode", shift, shift + 30, True, b)],
        [SimpleNamespace(rank=i) for i in range(2)],
        joins,
    )


class CriticalTest(unittest.TestCase):
    def test_stream_gaps_and_offsets(self):
        g = critical.build(*sample())
        self.assertEqual(g, critical.build(*sample(18000)))
        self.assertEqual(g["summary"]["model_us"], 20)
        self.assertEqual(g["nodes"][1]["transfer"], 6)
        xs = [g["edges"][i] for i in g["nodes"][1]["incoming"]]
        self.assertEqual([x["wait"] for x in xs], [5, 0])
        self.assertEqual([x["slack"] for x in xs], [5, 0])
        self.assertEqual([x["comm"] for x in xs], [2, 4])
        self.assertEqual(xs[1]["events"][0][0], 3)

    def test_later_independent_stream_adds_slack(self):
        g = critical.build(*sample(extra_stream=True))
        self.assertEqual(g["summary"]["model_us"], 26)
        self.assertEqual(g["nodes"][1]["slack"], 6)
        self.assertEqual(g["edges"][0]["slack"], 11)

    def test_summary_exposes_source_pair_and_residual(self):
        steps, ranks, joins = sample()
        steps[0].kernels[-1].end += 3
        g = critical.build(steps, ranks, joins)
        self.assertEqual(g["summary"]["end_difference_us"], -3)
        self.assertEqual(g["summary"]["max_wait_difference_us"], 3)
        h = g["summary"]["highlights"][0]
        self.assertEqual(
            (h["last_ranks"], h["first_rank"], h["first_event_id"], h["last_event_id"]),
            ([1], 0, 2, 4),
        )
        self.assertIn("Representative GPU", critical.report({"critical": g})[0])
        self.assertNotIn("edges", critical.brief({"critical": g}))
        self.assertEqual(critical.report(None), [])

    def test_tied_arrivals_do_not_create_one_culprit(self):
        steps, ranks, joins = sample()
        steps[0].kernels[-1].start = 14
        g = critical.build(steps, ranks, joins)
        self.assertEqual(g["summary"]["highlights"], [])
        self.assertTrue(all(e["slack"] == 0 for e in g["edges"]))

    def test_missing_or_clipped_event_does_not_supply_join(self):
        steps, ranks, joins = sample()
        steps[1].end = 19
        g = critical.build(steps, ranks, joins)
        self.assertEqual(g["summary"]["joins"], 0)
        self.assertEqual(g["summary"]["skipped"], 1)
        self.assertEqual(critical.build([], [], [])["unavailable"], "no_stream")

    def test_missing_peer_keeps_collective_opaque(self):
        steps, ranks, joins = sample()
        steps[1].kernels[-1].stream = None
        m = critical.build(steps, ranks, joins)["summary"]
        self.assertEqual((m["skipped"], m["fixed_comm"], m["joins"]), (1, 1, 0))

    def test_bad_order_is_not_a_dependency(self):
        steps, ranks, joins = sample()
        steps[0].kernels[0].end = 10
        self.assertEqual(critical.build(steps, ranks, joins)["unavailable"], "overlap")

    def test_cyclic_matches(self):
        steps, ranks, joins = sample()
        c = gpu(21, 23, "comm", "AR", 5)
        d = gpu(21, 23, "comm", "AR", 6)
        joins.append(
            dict(
                dim="tp",
                ordinal=2,
                op="all_reduce",
                members=[(0, c), (1, steps[1].kernels[1])],
            )
        )
        joins[0]["members"][1] = (1, d)
        steps[0].kernels.append(c)
        steps[1].kernels.append(d)
        self.assertEqual(critical.build(steps, ranks, joins)["unavailable"], "cycle")

    def test_raw_delta_with_offsets(self):
        x = critical.waterfall(
            {"compute": 21.0004, "idle": 6}, {"compute": 19, "idle": 11.0004}
        )
        self.assertEqual(x["delta"], 3)
        self.assertEqual(x["items"][0]["key"], "idle")
        self.assertAlmostEqual(sum(v["delta"] for v in x["items"]) + x["residual"], 3)
