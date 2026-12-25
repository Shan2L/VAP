from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from vap.analysis.parallel import baseline, forecast, layout, work
from vap.analysis.parallel.layout import Plan
from vap.remote import rules

BUILD = next(iter(forecast.VERIFIED))
SHAPE = {
    "hidden_size": 2048,
    "kv_heads": 2,
    "head_dim": 256,
    "experts": 256,
    "dtype_bytes": 2,
}


def kernel(kind, name, start, us, stream=1, external=None):
    return SimpleNamespace(
        kind=kind,
        name=name,
        start=start,
        end=start + us,
        duration=us,
        stream=stream,
        external=external,
    )


def step(phase, *kernels):
    comms = [k for k in kernels if k.kind == "comm"]
    return SimpleNamespace(phase=phase, name=phase, kernels=list(kernels), comms=comms)


def row(kind, us, dims=None, place="", name="k", calls=1, hidden=0.0):
    return {
        "kind": kind,
        "name": name,
        "place": place,
        "dims": dims,
        "us": us,
        "hidden_us": hidden,
        "calls": calls,
    }


class WorkTests(unittest.TestCase):
    def decode(self, swap=False):
        second = 25 if swap else 15
        return step(
            "decode",
            kernel("gemm", "up", 0, 10),
            kernel("moe", "experts", 12, 100, stream=2),
            kernel("gemm", "down", second, 20),
            kernel("comm", "ar", 120, 50),
            kernel("other", "sample", 180, 5),
        )

    def prefill(self):
        return step(
            "prefill",
            kernel("gemm", "eager a", 0, 90, external=1),
            kernel("gemm", "eager b", 100, 90, external=2),
            kernel("comm", "ar", 200, 900),
            kernel("other", "sample", 1200, 5),
        )

    def test_shapes_come_from_the_prefill_step(self) -> None:
        shapes = {1: [[2048, 2048], [2048, 256]], 2: [[2048, 128], [128, 2048]]}
        table = work.table([[self.decode()]], [self.prefill()], shapes)
        rows = {r["name"]: r for r in table["rows"]}
        self.assertEqual(rows["up"]["dims"], [2048, 256])
        self.assertEqual(rows["down"]["dims"], [128, 2048])
        self.assertIsNone(rows["experts"]["dims"])
        self.assertEqual(rows["sample"]["place"], "last")

    def test_two_streams_in_another_order_are_the_same_step(self) -> None:
        steps = [[self.decode(), self.decode(swap=True)]]
        table = work.table(steps, [], {})
        self.assertEqual((table["steps"], table["covered"]), (2, 1.0))
        self.assertIsNone(table["shapes_from"])

    def test_time_under_the_busier_stream_is_hidden_once(self) -> None:
        rows = {r["name"]: r for r in work.table([[self.decode()]], [], {})["rows"]}
        self.assertEqual(rows["experts"]["hidden_us"], 0)
        self.assertEqual(rows["down"]["hidden_us"], 20)
        self.assertEqual(rows["up"]["hidden_us"], 0)
        seen = sum(r["us"] - r["hidden_us"] for r in rows.values())
        self.assertEqual(seen, 10 + 100 + 5)

    def test_a_prefill_with_other_gemms_gives_no_shapes(self) -> None:
        other = self.prefill()
        del other.kernels[1]
        table = work.table([[self.decode()]], [other], {1: [[2048, 2048], [2048, 256]]})
        self.assertTrue(all(r["dims"] is None for r in table["rows"]))


class RuleTests(unittest.TestCase):
    def size(self, dims, place="", a=4, b=8):
        return forecast._sizes(row("gemm", 1, dims, place), SHAPE, a, b)

    def test_a_split_side_gets_smaller_and_a_whole_one_does_not(self) -> None:
        self.assertEqual(self.size([2048, 3072]), (2048, 1536, "split"))
        self.assertEqual(self.size([1024, 2048]), (512, 2048, "split"))
        self.assertEqual(self.size([2048, 256]), (2048, 256, "same"))
        self.assertEqual(self.size([2048, 1]), (2048, 1, "same"))
        self.assertEqual(self.size([2048, 2048]), (2048, 1024, "split"))
        self.assertEqual(self.size([100, 200]), (100, 200, "unknown"))

    def test_keys_and_values_stop_shrinking_at_one_head(self) -> None:
        self.assertEqual(self.size([2048, 2560], "qkv"), (2048, 1536, "qkv"))
        self.assertEqual(self.size([2048, 5120], "qkv", 1, 2), (2048, 2560, "qkv"))

    def test_small_products_keep_their_fixed_time(self) -> None:
        points = [[1, 13.0], [1024, 13.0], [2048, 26.0]]
        self.assertEqual(forecast._curve(points, 2048 * 512), 13.0)
        self.assertEqual(forecast._curve(points, 2048 * 1536), 19.5)
        self.assertEqual(forecast._curve(points, 2048 * 4096), 52.0)

    def test_every_kind_has_its_rule(self) -> None:
        table = {
            "rows": [
                row("moe", 101, name="fused_moe_kernel"),
                row("moe", 50, name="topkGating"),
                row("attention", 40),
                row("linear", 21),
                row("other", 1, [[2048], [2048]]),
                row("other", 9, place="last"),
                row("other", 9),
            ]
        }
        rows = forecast.compute_rows(table, SHAPE, 4, Plan(8), 64, 64, {})
        self.assertEqual(
            [(r["rule"], r["expected_us"]) for r in rows],
            [
                ("split", 51),
                ("same", 50),
                ("kv_heads", 40),
                ("split", 11),
                ("same", 1),
                ("same", 9),
                ("unknown", 9),
            ],
        )


class LayoutTests(unittest.TestCase):
    def ops(self, plan, shape=SHAPE):
        rows = layout.exchanges(plan, 16, 40, shape)
        return [(r["dim"], r["op"], r["cards"], r["count"]) for r in rows]

    def test_who_exchanges_the_tokens_of_an_expert_layer(self) -> None:
        self.assertEqual(self.ops(Plan(8, 1, 1, True)), [])
        self.assertEqual(
            self.ops(Plan(4, 1, 2)),
            [("ep", "all_gather", 2, 40), ("ep", "reduce_scatter", 2, 40)],
        )
        self.assertEqual(
            self.ops(Plan(4, 1, 2, True)),
            [
                ("ep", "all_gather", 8, 40),
                ("ep", "reduce_scatter", 8, 40),
                ("tp", "all_gather", 4, 40),
            ],
        )
        # Replicas of a dense model never meet.
        self.assertEqual(self.ops(Plan(1, 1, 8), SHAPE | {"experts": None}), [])

    def test_which_cards_talk_to_each_other(self) -> None:
        self.assertEqual(
            layout.groups(Plan(4, 1, 2), "tp"), [[0, 1, 2, 3], [4, 5, 6, 7]]
        )
        self.assertEqual(
            layout.groups(Plan(4, 1, 2), "ep"), [[0, 4], [1, 5], [2, 6], [3, 7]]
        )
        self.assertEqual(layout.groups(Plan(4, 1, 2, True), "ep"), [list(range(8))])
        self.assertEqual(
            layout.groups(Plan(2, 2, 2), "pp"), [[0, 2], [1, 3], [4, 6], [5, 7]]
        )
        self.assertEqual(
            layout.groups(Plan(2, 2, 2, True), "ep"), [[0, 1, 4, 5], [2, 3, 6, 7]]
        )

    def test_replicas_take_memory_from_each_other(self) -> None:
        """Logged on R9700: 8.6 GiB for TP4 with two replicas, too little for DP8."""
        facts = {"weights_gib": 16.43, "kv_gib": 3.46, "kv_tokens": 340_588}
        shape = SHAPE | {"expert_width": 512}
        kv = lambda *plan: baseline.memory(facts, shape, 40, Plan(4), Plan(*plan))[
            "kv_gib"
        ]
        self.assertAlmostEqual(kv(4, 1, 2), 8.6, delta=0.5)
        self.assertLess(kv(1, 1, 8), 0)

    def test_memory_matches_measured_logs(self) -> None:
        """Qwen3.6-35B-A3B on 4 and 8 cards, Qwen3-0.6B on 1 and 4 cards."""
        moe = SHAPE | {"expert_width": 512}
        dense = {"hidden_size": 1024, "kv_heads": 8, "dtype_bytes": 2}
        for shape, layers, base, target, facts, weights, tokens in (
            (moe, 40, 4, 8, (16.43, 3.91, 384_279), 8.26, 1_193_653),
            (dense, 28, 1, 4, (1.12, 26.83, 251_168), 0.29, 1_022_480),
        ):
            facts = dict(zip(("weights_gib", "kv_gib", "kv_tokens"), facts))
            got = baseline.memory(facts, shape, layers, Plan(base), Plan(target))
            self.assertAlmostEqual(got["weights_gib"], weights, delta=0.1)
            self.assertAlmostEqual(got["kv_tokens"] / tokens, 1, delta=0.03)


class ForecastTests(unittest.TestCase):
    def setUp(self) -> None:
        mean = dict.fromkeys(
            ("gemm", "attention", "moe", "linear", "other", "memcpy"), 0.0
        )
        mean |= {"moe": 40_000, "attention": 10_000, "other": 100}
        mean |= {"overlap": 0, "comm_wait": 5000}
        mean |= {"comm_xfer": 8000, "comm_unmatched": 0, "pp_xfer": 0}
        mean |= {"bubble": 0, "idle": 9000}
        rows = [
            row("moe", 40_000, name="fused_moe", calls=40),
            row("attention", 10_000, calls=10),
            # Starts in 10 us, the fixed part of every kernel.
            row("other", 100, [[2048], [2048]], calls=10),
        ]
        self.base = {
            "schema_version": 1,
            "meta": {
                "topology": {"tp": 4},
                "gpus": 4,
                "parallel": "TP4",
                "model_shape": SHAPE,
                "facts": dict(zip(("vllm", "runner"), BUILD)),
                "layout": {"num_layers": 40},
                "bench": {"tpot_ms_mean": 75.0, "itl_ms_median": 72.0},
                "deployment": {
                    "devices": [f"/dev/dri/renderD{128 + i}" for i in range(4)]
                },
            },
            "phases": {
                "decode": {
                    "work": {"rows": rows, "shapes_from": "prefill"},
                    "sequences_per_step": 64,
                    "mean": {"__step__": mean},
                    "collectives": [
                        {
                            "dim": "tp",
                            "op": "all_reduce",
                            "role": "mlp",
                            "count_per_step": 80,
                            "xfer_us_mean": 100.0,
                        }
                    ],
                }
            },
        }
        order = [f"0000:{i:02x}:00.0" for i in range(8)]
        self.profile = {
            "measured": "2026-12-23 12:00:00",
            "rules": {name: known[0] for name, known in rules.KNOWN.items()},
            "image": "image",
            "names": [*[BUILD[2]] * 7, "AMD Radeon Graphics"],
            "order": order,
            "cards": [
                {"pci": pci, "node": f"renderD{128 + i}"} for i, pci in enumerate(order)
            ],
            "collectives": {
                "all_reduce": {"4": [[262144, 80.0]], "8": [[262144, 120.0]]},
                "all_gather": {"2": [[262144, 50.0]], "4": [[262144, 90.0]]},
                "reduce_scatter": {"2": [[262144, 60.0]], "4": [[262144, 70.0]]},
                "send_recv": {"2": [[262144, 30.0]]},
            },
        }
        self.cards = [f"/dev/dri/renderD{128 + i}" for i in range(8)]

    def predict(self, plan=8, **changes):
        target = changes.pop("target", self.profile)
        return forecast.predict(
            self.base, plan, self.cards, target, self.profile, **changes
        )

    def test_ideal_expected_and_range(self) -> None:
        got = self.predict()
        # Experts of 4 cards and both KV heads, without starting costs, on 8 cards.
        self.assertAlmostEqual(got["ideal_ms"], (4 * 39.6 + 2 * 9.9) / 8)
        self.assertAlmostEqual(
            got["ideal_ms"] + sum(got["losses_ms"].values()), got["expected_ms"]
        )
        # One KV head per card either way, so eight cards do the attention four times.
        self.assertAlmostEqual(got["copies_ms"]["attention"], 9.9 - 2 * 9.9 / 8)
        self.assertAlmostEqual(got["copies_ms"]["experts"], 0)
        self.assertAlmostEqual(
            sum(got["copies_ms"].values()), got["losses_ms"]["copies"]
        )
        parts = got["parts_ms"]
        # The experts halve but for the starting costs; attention stays.
        self.assertAlmostEqual(parts["compute"]["expected"], 0.4 + 19.8 + 10 + 0.1)
        self.assertAlmostEqual(parts["transfer"]["expected"], 80 * 0.120)
        # The baseline needs 20 us beyond the test; no layout is to blame for them.
        self.assertAlmostEqual(got["inherited_ms"], 1.6)
        self.assertAlmostEqual(got["forecast_ms"], got["expected_ms"] + 1.6)
        self.assertTrue(got["checked"])
        self.assertEqual(parts["wait"], {"baseline": 5.0, "expected": 5.0})
        self.assertAlmostEqual(
            got["expected_ms"], sum(p["expected"] for p in parts.values())
        )
        self.assertAlmostEqual(sum(p["baseline"] for p in parts.values()), 75.0)
        self.assertLessEqual(got["range_ms"][0], got["expected_ms"])
        self.assertGreaterEqual(got["range_ms"][1], got["expected_ms"])

    def test_another_build_or_runner_is_not_verified(self) -> None:
        for change in ({"vllm": "0.33.0"}, {"runner": "V2"}, {"vllm": None}):
            with self.subTest(change):
                facts = self.base["meta"]["facts"]
                with mock.patch.dict(facts, change):
                    got = self.predict()
                self.assertFalse(got["checked"])
                self.assertEqual(len(got["unproven"]), 1)
                # It is still a forecast, with the same numbers.
                self.assertAlmostEqual(
                    got["expected_ms"], self.predict()["expected_ms"]
                )
        self.profile["names"] = ["AMD Radeon Pro W7900"] * 8
        self.assertFalse(self.predict()["checked"])

    def test_a_forecast_holds_only_when_every_part_does(self) -> None:
        got = self.predict()
        parts = {key: row["expected"] for key, row in got["parts_ms"].items()}
        parts["transfer"] += got["inherited_ms"]
        tpot = got["forecast_ms"]
        self.assertEqual(forecast.misses(got, tpot, parts), [])
        # The right total from two wrong parts is no proof.
        shifted = {
            **parts,
            "compute": parts["compute"] - 8,
            "transfer": parts["transfer"] + 8,
        }
        self.assertEqual(
            [key for key, _ in forecast.misses(got, tpot, shifted)],
            ["compute", "transfer"],
        )
        self.assertEqual(
            [key for key, _ in forecast.misses(got, tpot * 1.2, parts)], ["total"]
        )

    def test_every_mix_keeps_its_books(self) -> None:
        for plan in (Plan(4, 2), Plan(2, 4), Plan(4, 1, 2), Plan(4, 1, 2, True)):
            with self.subTest(plan):
                got = self.predict(plan=plan)
                self.assertAlmostEqual(
                    got["ideal_ms"] + sum(got["losses_ms"].values()), got["expected_ms"]
                )
                self.assertAlmostEqual(got["ideal_ms"], self.predict()["ideal_ms"])
                self.assertFalse(got["checked"])

    def test_the_largest_batch_sets_the_speed_of_a_pipeline(self) -> None:
        self.assertAlmostEqual(forecast.largest(Plan(4, 2), 60), 40)
        self.assertAlmostEqual(forecast.largest(Plan(2, 2, 2), 60), 20)
        got = self.predict(plan=Plan(4, 2))
        kernels = {k["kind"]: k["expected_us"] for k in got["kernels"]}
        self.assertAlmostEqual(kernels["attention"], 10_000 * (0.58 + 0.42 * 2 / 3))
        # Both stages are idle once and hand over once.
        self.assertAlmostEqual(got["losses_ms"]["idle"], 2 * 9.0)
        self.assertAlmostEqual(got["losses_ms"]["handover"], 2 * 5.3)

    def test_replicas_of_experts_are_not_mixed_with_a_pipeline(self) -> None:
        with self.assertRaisesRegex(forecast.NotPredictable, "互相空等"):
            self.predict(plan=Plan(2, 2, 2))
        self.base["meta"]["model_shape"] = SHAPE | {"experts": None}
        self.assertGreater(self.predict(plan=Plan(2, 2, 2))["forecast_ms"], 0)

    def test_a_measured_layout_corrects_a_similar_one(self) -> None:
        plain = self.predict(plan=Plan(4, 2))
        parts = {key: row["expected"] for key, row in plain["parts_ms"].items()}
        parts["transfer"] += plain["inherited_ms"]
        parts["idle"] += 20
        tpot = plain["forecast_ms"] + 20
        target = self.predict(plan=Plan(4, 2, 1, True), sample="TP4×PP2")
        got = forecast.adjusted(target, plain, tpot, parts)
        self.assertAlmostEqual(got["forecast_ms"], target["forecast_ms"] + 20)
        self.assertAlmostEqual(
            got["parts_ms"]["idle"]["expected"],
            target["parts_ms"]["idle"]["expected"] + 20,
        )
        self.assertAlmostEqual(
            got["ideal_ms"] + sum(got["losses_ms"].values()), got["expected_ms"]
        )
        self.assertAlmostEqual(
            got["expected_ms"], sum(row["expected"] for row in got["parts_ms"].values())
        )
        # New code makes the correction less certain, not useless.
        wide = forecast.adjusted({**target, "changed": True}, plain, tpot, None)
        self.assertGreater(wide["range_ms"][1], got["range_ms"][1])
        self.assertAlmostEqual(wide["forecast_ms"], got["forecast_ms"])

    def test_only_similar_layouts_are_compared(self) -> None:
        plans = [Plan(8), Plan(4, 2), Plan(2, 4), Plan(4, 1, 2), Plan(2, 2, 2)]
        near = lambda *plan: forecast.nearest(Plan(*plan), plans)
        self.assertEqual(
            [near(8, 1, 1, True), near(4, 2, 1, True), near(1, 8)], [0, 1, 2]
        )
        self.assertEqual([near(1, 1, 8), near(2, 2, 2, True)], [3, 4])
        self.assertIsNone(near(1, 2, 4))

    def test_the_batches_of_a_traced_pipeline_are_used(self) -> None:
        def even(pp, batch):
            meta = {"topology": {"pp": pp, "dp": 1}, "concurrency": 64}
            return forecast.evenness(
                {"meta": meta, "phases": {"decode": {"largest_batch": batch}}}
            )

        self.assertAlmostEqual(forecast.largest(Plan(4, 2), 64, even(2, 43)), 43)
        # Equal batches with two stages are equal with four as well.
        self.assertAlmostEqual(forecast.largest(Plan(2, 4), 64, even(2, 32)), 16)
        self.assertIsNone(even(1, 64))
        self.assertGreater(
            self.predict(plan=Plan(4, 2))["parts_ms"]["compute"]["expected"],
            self.predict(plan=Plan(4, 2), even=1.0)["parts_ms"]["compute"]["expected"],
        )

    def test_changed_code_is_named_only_where_it_matters(self) -> None:
        code = {name: known[0] for name, known in rules.KNOWN.items()}
        code["Scheduler.schedule"] = "new"
        self.profile["rules"] = code
        named = lambda plan: [
            t for t in self.predict(plan=plan)["unproven"] if "改过" in t
        ]
        self.assertEqual(named(Plan(8)), [])
        self.assertEqual(len(named(Plan(4, 2))), 1)
        self.assertIn("PP 分批", named(Plan(4, 2))[0])
        self.assertEqual(named(Plan(4, 1, 2)), [])

    def test_a_slow_link_in_another_group_counts(self) -> None:
        def pairs(slow):
            return [
                [i, j, 262_144 / 1e3 / (25 if j == slow else 50)]
                for j in range(8)
                for i in range(j)
            ]

        def layers(slow):
            self.profile["pairs"] = {"262144": pairs(slow)}
            rows = self.predict(plan=Plan(4, 1, 2))["transfers"]
            return rows[0]["expected_us"]

        # The probe timed groups of four on cards 0-3 only. A ring over four cards sends
        # 1.5 times the tensor, here half of 262144 bytes, at 25 instead of 50 GB/s.
        self.assertAlmostEqual(
            layers(7) - layers(None), 1.5 * 131_072 * (1 / 25 - 1 / 50) / 1e3
        )

    def test_replicas_share_the_experts_but_not_the_requests(self) -> None:
        got = self.predict(plan=Plan(4, 1, 2))
        kernels = {k["name"] + k["kind"]: k["expected_us"] for k in got["kernels"]}
        # Half the requests per card. Experts see both halves, but each card has half of them.
        self.assertAlmostEqual(kernels["fused_moemoe"], 40_000 * (0.26 + 0.74 / 2))
        self.assertAlmostEqual(kernels["kattention"], 10_000 * (0.58 + 0.42 / 2))

    def test_a_test_of_other_cards_is_not_used_for_the_baseline(self) -> None:
        self.base["meta"]["deployment"]["devices"] = self.cards[4:]
        got = self.predict()
        self.assertIsNone(got["transfers"][0]["tested_us"])
        self.assertAlmostEqual(got["transfers"][0]["expected_us"], 120.0)

    def test_refusals(self) -> None:
        good = copy.deepcopy(self.base)
        decode = lambda run: run["phases"]["decode"]
        for change in (
            lambda run: run["meta"].update(gpus=8),
            lambda run: run["meta"].update(topology={"tp": 1}, gpus=1),
            lambda run: decode(run)["work"].update(shapes_from=None),
            lambda run: run["meta"].update(bench={}),
            lambda run: run["meta"].update(model_shape=None),
            lambda run: decode(run)["work"]["rows"].append(row("gemm", 9000)),
        ):
            self.base = copy.deepcopy(good)
            change(self.base)
            with self.assertRaises(forecast.NotPredictable):
                self.predict()
        self.base = good
        with self.assertRaises(forecast.NotPredictable):
            self.predict(target=None)
        with self.assertRaises(forecast.NotPredictable):
            forecast.predict(good, 6, self.cards[:6], self.profile)

    def test_a_locked_prediction_shows_later_edits(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = forecast.lock(self.predict(), Path(folder))
            self.assertTrue(forecast.intact(path))
            path.chmod(0o644)
            path.write_text(path.read_text("utf-8").replace("75.0", "74.0"), "utf-8")
            self.assertFalse(forecast.intact(path))


if __name__ == "__main__":
    unittest.main()
