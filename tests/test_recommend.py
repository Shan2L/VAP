from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vap.analysis import choice_map, goodput, recommend
from vap.server import batch, explain
from vap.server import recommend as page
from vap.server import settings


def run(name, speed, tpot=50.0, **changes):
    row = {
        "run": name,
        "model": "m",
        "host": "h",
        "image": "i:1",
        "devices": ["/dev/dri/renderD128", "/dev/dri/renderD129"],
        "gpus": 2,
        "parallel": "TP2",
        "concurrency": 64,
        "timing_source": "profiler_off",
        "bench": {"output_tok_s": speed, "tpot_ms_mean": tpot, "ttft_ms_mean": 1000.0},
        "workload": {"--random-input-len": 2048, "--max-concurrency": 64},
        "deployment": {"image_tag": "1", "devices": ["x"], "env.A": "1"},
        "facts": {"runner": "V1", "kv_tokens": 1000},
    }
    return row | changes


def tp4(name, speed, tpot=40.0, **changes):
    four = {"devices": [f"/dev/dri/renderD{128 + i}" for i in range(4)]}
    return run(name, speed, tpot, gpus=4, parallel="TP4", **(four | changes))


class RecommendTests(unittest.TestCase):
    def choice(self, runs, goal=None, per_card=False):
        groups = recommend.build(runs, goal, per_card)["groups"]
        self.assertEqual(len(groups), 1)
        return groups[0]["points"], groups[0]["choice"]

    def test_a_clear_winner_needs_repeats(self) -> None:
        runs = [run("a", 700), run("b", 710), tp4("c", 900)]
        points, choice = self.choice(runs)
        self.assertEqual(choice["status"], "repeat")
        self.assertEqual(points[choice["next"][0]]["parallel"], "TP4")
        points, choice = self.choice([*runs, tp4("d", 910)])
        self.assertEqual(choice["status"], "best")
        self.assertEqual(points[choice["best"]]["output_tok_s"]["mean"], 905)

    def test_overlapping_repeats_are_a_tie(self) -> None:
        runs = [run("a", 700), run("b", 800), tp4("c", 780), tp4("d", 820)]
        self.assertEqual(self.choice(runs)[1]["status"], "tie")

    def test_per_card_and_limits_change_the_pick(self) -> None:
        runs = [run("a", 700), run("b", 710), tp4("c", 900), tp4("d", 910)]
        points, choice = self.choice(runs, per_card=True)
        self.assertEqual(points[choice["best"]]["parallel"], "TP2")
        points, choice = self.choice(runs, {"tpot_ms": 45}, per_card=True)
        self.assertEqual(points[choice["best"]]["parallel"], "TP4")
        self.assertEqual(self.choice(runs, {"gpus": 1})[1]["status"], "none")

    def test_only_requests_within_both_limits_count(self) -> None:
        def requests(*rows):
            return {"seconds": 10.0, "asked": 4, "requests": [[*r, 100] for r in rows]}

        small = requests((1, 50), (1, 50), (1, 50), (1, 120))
        large = requests(*[(1, 50)] * 4)
        runs = [run("a", 40, requests=small), run("b", 40, requests=small)]
        runs += [tp4("c", 70, requests=large), tp4("d", 70, requests=large)]
        goal = {"ttft_s": 10, "tpot_ms": 100, "share": 0.7}
        points, choice = self.choice(runs, goal, per_card=True)
        two, four = points
        self.assertEqual(
            (two["goodput"]["tok_s"]["mean"], two["goodput"]["slow"]["mean"]),
            (30, 0.25),
        )
        # 40 / 4 cards against 30 / 2 cards.
        self.assertAlmostEqual(four["versus"]["ratio"], 10 / 15)
        self.assertEqual(points[choice["best"]]["parallel"], "TP2")
        points, choice = self.choice(runs, goal | {"share": 0.9}, per_card=True)
        self.assertEqual(points[choice["best"]]["parallel"], "TP4")
        self.assertEqual(points[1]["versus"], {"ratio": None})

    def test_zero_goodput_and_missing_request_details_cannot_win(self) -> None:
        def requests(*rows):
            return {
                "seconds": 10.0,
                "asked": len(rows),
                "requests": [[*r, 100] for r in rows],
            }

        missed = requests((5.0, 50.0))
        met = requests((1.0, 50.0))
        runs = [
            run("a", 100, requests=missed),
            run("b", 100, requests=missed),
            tp4("c", 90, requests=met),
            tp4("d", 90, requests=met),
        ]
        points, choice = self.choice(
            runs, {"ttft_s": 3.5, "tpot_ms": 105, "share": None}, True
        )
        self.assertEqual(points[choice["best"]]["parallel"], "TP4")
        self.assertEqual(points[1]["versus"], {"ratio": None})
        points, _ = self.choice(
            runs, {"ttft_s": 3.5, "tpot_ms": 105, "share": 0.0}, True
        )
        self.assertEqual(points[1]["versus"], {"ratio": None})

        unverified = [
            run("u1", 120, requests=met),
            run("u2", 120),
            tp4("v1", 90, requests=met),
            tp4("v2", 90, requests=met),
        ]
        points, choice = self.choice(
            unverified, {"ttft_s": 3.5, "tpot_ms": 105, "share": 0.95}, True
        )
        self.assertEqual(points[choice["best"]]["parallel"], "TP4")
        self.assertFalse(points[0]["meets"])

    def test_requests_are_read_from_the_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(goodput.read(Path(folder)))
            bench = {"duration": 4.0, "num_prompts": 3, "ttfts": [1.0, 2.0, 0.0]}
            bench |= {"itls": [[0.5, 0.5], [], []], "output_lens": [11, 1, 0]}
            (Path(folder) / "vllm_bench.json").write_text(json.dumps(bench))
            data = goodput.read(Path(folder))
        self.assertEqual(data["requests"], [[1.0, 100.0, 11], [2.0, 0.0, 1]])
        found = goodput.score(data, 1.5, None)
        self.assertEqual(
            (found["tok_s"], found["share"], found["late"]), (11 / 4, 1 / 3, 1 / 3)
        )

    def test_other_machines_are_other_groups(self) -> None:
        runs = [run("a", 1), run("b", 1, host="x"), run("c", 1, model="y")]
        self.assertEqual(len(recommend.build(runs)["groups"]), 3)

    def test_a_collection_compares_its_different_settings(self) -> None:
        other = {"deployment": {"image_tag": "1", "--max-num-seqs": 128}}
        runs = [run("a", 700), run("b", 710), run("c", 800, **other)]
        (group,) = recommend.build(runs)["groups"]
        self.assertEqual([p["runs"] for p in group["points"]], [["c"], ["a", "b"]])
        self.assertEqual(group["points"][0]["differs"]["--max-num-seqs"], 128)
        self.assertEqual(group["points"][1]["differs"]["--max-num-seqs"], None)
        longer = {"workload": {"--random-input-len": 4096}}
        groups = recommend.build([*runs, run("d", 1, **longer)])["groups"]
        self.assertEqual(
            {g["differs"]["--random-input-len"] for g in groups}, {2048, 4096}
        )

    def test_a_repeat_with_a_full_cache_is_left_out(self) -> None:
        full = {"runner": "V1", "runtime": {"kv_blocked": 0.7}}
        points, _ = self.choice([run("a", 700), run("b", 500, facts=full)])
        self.assertEqual((points[0]["runs"], points[0]["dropped"]), (["a"], ["b"]))
        points, _ = self.choice([run("b", 500, facts=full)])
        self.assertTrue(points[0]["kv_full"])

    def test_the_frontier_keeps_what_nothing_beats(self) -> None:
        runs = [
            run("a", 700, 50),
            tp4("b", 900, 40),
            run("c", 950, 90, concurrency=256),
        ]
        points, _ = self.choice(runs)
        front = {(p["parallel"], p["concurrency"]) for p in points if p["frontier"]}
        self.assertEqual(front, {("TP4", 64), ("TP2", 256)})

    def test_only_configurations_that_keep_the_goal_form_the_frontier(self) -> None:
        runs = [run("a", 700, 50), tp4("b", 900, 40)]
        points, _ = self.choice(runs, {"gpus": 2})
        self.assertEqual(
            [(p["parallel"], p["frontier"]) for p in points],
            [("TP2", True), ("TP4", False)],
        )

    def test_a_slower_first_token_alone_can_lose_the_frontier(self) -> None:
        def slow(first):
            return {"output_tok_s": 700, "tpot_ms_mean": 50.0, "ttft_ms_mean": first}

        runs = [run("a", 700, bench=slow(1000)), tp4("b", 700, bench=slow(900))]
        points, _ = self.choice(runs)
        self.assertEqual(
            {p["parallel"]: p["frontier"] for p in points}, {"TP2": False, "TP4": True}
        )

    def test_latency_is_compared_at_the_wanted_share(self) -> None:
        rows = [[i, 10.0 * i, 10] for i in range(1, 11)]
        requests = {"seconds": 1.0, "asked": 10, "requests": rows}
        for share, first in ((0.5, 5000), (0.9, 9000), (None, 9000)):
            (point,), _ = self.choice(
                [run("a", 100, requests=requests)], {"share": share}
            )
            self.assertEqual(
                (point["ttft_ms"]["mean"], point["tpot_ms"]["mean"]),
                (first, first / 100),
            )

    def test_the_map_names_the_best_layout_for_every_pair_of_limits(self) -> None:
        def requests(first, each):
            rows = [[first, each, 100]] * 10
            return {"seconds": 10.0, "asked": 10, "requests": rows}

        # Two cards do more each, four answer sooner. A second load of TP2 is no other layout.
        runs = [
            run("a", 100, requests=requests(4.0, 60.0)),
            run("b", 100, requests=requests(3.5, 62.0), concurrency=32),
            tp4("c", 100, requests=requests(2.0, 30.0)),
            tp4("old", 100, deployment={"env.A": "2"}),
        ]
        goal = {"share": 0.9, "ttft_s": 0.1, "tpot_ms": 1}
        (group,) = recommend.build(runs, goal, True, True)["groups"]
        names = [p["parallel"] for p in group["points"]]
        found = group["map"]

        def at(first, each):
            place = []
            for value, key, count in ((first, "ttft_s", 96), (each, "tpot_ms", 64)):
                low, high = found[key]
                place.append(int(count * math.log(value / low) / math.log(high / low)))
            cell = found["cells"][place[1]][place[0]]
            return names[cell] if cell >= 0 else None

        self.assertEqual(
            [at(4.2, 63), at(3.7, 65), at(4.2, 40), at(2.2, 65)],
            ["TP2", "TP2", "TP4", "TP4"],
        )
        self.assertIsNone(at(1.8, 65))
        self.assertIsNone(at(4.2, 26))
        self.assertEqual({len(region["points"]) for region in found["regions"]}, {1, 2})
        self.assertIsNone(recommend.build(runs, goal, True)["groups"][0]["map"])
        self.assertIsNone(
            recommend.build([run("a", 1)], goal, True, True)["groups"][0]["map"]
        )

    def test_thin_strips_go_to_a_close_neighbour_only(self) -> None:
        cells = [[0] * 20 + [1] * 3 + [0] * 20 for _ in range(12)]
        for close, kept in ((0.97, 0), (0.80, 36)):
            grid = [list(row) for row in cells]
            rates = {0: [[close] * 43] * 12, 1: [[1.0] * 43] * 12}
            choice_map._merge(grid, rates)
            self.assertEqual(sum(row.count(1) for row in grid), kept)

    def test_runs_without_timing_are_listed(self) -> None:
        runs = [run("a", None), run("b", 1, timing_source="profiled")]
        result = recommend.build(runs)
        self.assertEqual(result["groups"], [])
        self.assertEqual([row["run"] for row in result["skipped"]], ["a", "b"])


class PageTests(unittest.TestCase):
    def test_a_collection_is_required(self) -> None:
        with self.assertRaisesRegex(ValueError, "Collection"):
            page.answer({"tpot_ms": 50})

    def test_only_the_chosen_collection_is_compared(self) -> None:
        def row(*runs):
            return {
                "runs": [
                    {"run": name, "status": status, **more}
                    for name, status, more in runs
                ]
            }

        item = {"id": "c1", "name": "n", "state": "idle"}
        item["config"] = {"model_cfg": {"model_name": "m"}, "host": "h"}
        item["rows"] = [
            row(("a", "done", {}), ("b", "done", {}), ("x", "done", {"extra": True})),
            row(("c", "failed", {"error": "坏了"}), ("d", "pending", {})),
        ]
        answers = {"list": {"items": [{"id": "c1"}]}, "get": item}
        with tempfile.TemporaryDirectory() as folder:
            for name in ("a", "b", "c", "x", "free"):
                (Path(folder) / name).mkdir()
                env = {"HF_TOKEN": name, "PLAIN": name}
                config = {"container_cfg": {"env_vars": env}}
                (Path(folder) / name / "config.json").write_text(
                    json.dumps(config), "utf-8"
                )

            def load(path):
                digests = {
                    "env.HF_TOKEN": "1" + path.name,
                    "env.PLAIN": "2" + path.name,
                }
                return run(path.name, 700, deployment=digests)

            with (
                mock.patch.object(settings, "LOGS_DIR", Path(folder)),
                mock.patch.object(
                    batch, "answer", side_effect=lambda b: answers[b["action"]]
                ),
                mock.patch.object(page, "_load", side_effect=load),
            ):
                found = page.answer({"collection": "c1"})
                listed = page.answer({"list": True})
        (group,) = found["groups"]
        self.assertEqual([p["runs"] for p in group["points"]], [["a"], ["b"]])
        shown = group["points"][0]["differs"]
        self.assertEqual((shown["env.PLAIN"], shown["env.HF_TOKEN"]), ("a", "已隐藏"))
        self.assertEqual(found["skipped"], [{"run": "第 2 条", "reason": "坏了"}])
        self.assertEqual(found["collection"]["waiting"], 1)
        self.assertEqual(listed["items"][0]["layouts"], ["TP2"])

    def test_the_baseline_differs_only_in_its_layout(self) -> None:
        def made(name, tp, dp=1, **changes):
            sizes = {"tp": tp, "pp": 1, "dp": dp, "ep": 1}
            return run(name, 1, topology=sizes, gpus=tp * dp, **changes)

        target = made("t", 8)
        busier = made("c", 2, concurrency=32)
        other = made("o", 2, deployment={"env.A": "2"})
        rebuilt = made("r", 2, facts={"runner": "V1", "vllm": "0.33.0"})
        runs = [
            (rebuilt, True),
            (target, True),
            (made("one", 1), True),
            (made("untraced", 2), False),
            (busier, True),
            (other, True),
            (made("mixed", 2, 2), True),
        ]
        self.assertEqual(explain._base(target, runs)["run"], "one")
        self.assertEqual(
            explain._base(target, [(target, True), (made("four", 4), True)])["run"],
            "four",
        )
        # Expert parallelism belongs to the layout, and the limit is never reached.
        deployment = {
            "env.A": "1",
            "--enable-expert-parallel": True,
            "--max-num-seqs": 128,
        }
        experts = made("e", 4, deployment=deployment)
        experts["topology"]["ep"] = 4
        plain = made("p", 4, deployment={"env.A": "1", "--max-num-seqs": None})
        self.assertEqual(
            explain._base(experts, [(experts, True), (plain, True)])["run"], "p"
        )
        deployment["--max-num-seqs"] = 32
        self.assertIsNone(explain._base(experts, [(plain, True)]))
        # Without TP in the target one card is enough.
        self.assertEqual(explain._base(made("d", 1, 8), runs)["run"], "one")

    def test_a_run_with_a_full_cache_is_not_explained_for_the_others(self) -> None:
        def made(name, **changes):
            sizes = {"tp": 2, "pp": 1, "dp": 1, "ep": 1}
            return run(name, 1, topology=sizes, **changes)

        full = made("full", facts={"runner": "V1", "runtime": {"kv_blocked": 0.4}})
        good, bare = made("good"), made("bare")
        self.assertEqual(
            explain._repeat(full, [(full, True), (good, True)])["run"], "good"
        )
        self.assertEqual(
            explain._repeat(full, [(full, True), (bare, False)])["run"], "full"
        )
        self.assertIsNone(explain._repeat(bare, [(bare, False)]))

    def test_pauses_and_growing_context_are_told_apart(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(goodput.pace(Path(folder)))
            gaps = [0.040] * 100 + [0.9] + [0.050] * 100
            (Path(folder) / "vllm_bench.json").write_text(
                json.dumps({"itls": [gaps, []]})
            )
            found = goodput.pace(Path(folder))
        self.assertAlmostEqual(found["early"], 40.0)
        self.assertAlmostEqual(found["usual"], 45.0)

    def test_bad_limits_are_refused(self) -> None:
        for value in ("5", True, -1, float("nan")):
            with self.assertRaises(ValueError):
                page.answer({"tpot_ms": value})
        with self.assertRaises(ValueError):
            page.answer({"share": 90})


if __name__ == "__main__":
    unittest.main()
