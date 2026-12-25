import copy
import unittest

from vap.analysis.parallel import forecast, limit
from vap.analysis.parallel.layout import Plan

GB = 1e9
SPEED = {"memory_gb_s": 500.0, "tflops": 100.0, "link_gb_s": 50.0}
SHAPE = {
    "hidden_size": 2048,
    "head_dim": 256,
    "kv_heads": 2,
    "experts": 256,
    "dtype_bytes": 2,
    "layer_types": ["full_attention", "linear_attention"] * 2,
}
KV = 2 * 1000 * 64 * 2 * 2 * 256 * 2  # bytes of all requests in two layers


def run(plan=Plan(4), layer=("tp all_reduce", "tp all_reduce"), **changes):
    parts = dict.fromkeys(
        (*forecast.COMPUTE, "overlap", "comm_wait", "comm_xfer", "comm_unmatched"), 0.0
    )
    parts |= {"pp_xfer": 0.0, "bubble": 0.0, "between": 0.0, "idle": 100.0}
    parts |= {"attention": 300.0, "moe": 400.0, "comm_xfer": 50.0}
    gemm = {"kind": "gemm", "name": "Cijk", "place": "", "dims": [2048, 1024]}
    gemm |= {"us": 900.0, "hidden_us": 0.0, "calls": 4}
    return {
        "meta": {
            "topology": {"tp": plan.tp, "pp": plan.pp, "dp": plan.dp, "ep": 1},
            "concurrency": 64,
            "layout": {"num_layers": 4},
            "model_shape": SHAPE,
            "workload": {"--random-input-len": 1000, "--random-output-len": 500},
            "bench": {"tpot_ms_mean": 60.0},
            "exchanges": {"layer": list(layer)},
        }
        | changes,
        "phases": {
            "decode": {
                "work": {"rows": [gemm]},
                "per_token": {
                    "steps": 9,
                    "sequences": 64 / plan.dp / plan.pp,
                    "parts_us": parts,
                    "kernels": [
                        ["attention", "k", 3.0],
                        ["moe", "fused_moe", 3.0],
                        ["gemm", "g", 1.0],
                    ],
                },
            }
        },
    }


class LimitTests(unittest.TestCase):
    def parts(self, target, base=None, **more):
        return limit.gap(base or run(), target, SPEED, **more)["parts"]

    def test_only_healthy_hardware_sets_the_speed(self) -> None:
        places = [f"G{i}" for i in range(4)]
        speed = {
            a: {b: 28.0 if "G3" in (a, b) else 55.0 for b in places if b != a}
            for a in places
        }
        profile = {
            "order": places,
            "cards": [{"pci": g, "node": g} for g in places],
            "compute": [{"memory_gb_s": x} for x in (600, 610, 605, 300)],
            "bench": {
                "peak_tops": {"bf16": [170, 171, 172, 90]},
                "transfers": {"places": places, "gb_s": speed},
            },
        }
        found = limit.speeds(profile)
        self.assertEqual((found["memory_gb_s"], found["tflops"]), (605, 171))
        self.assertEqual(found["link_gb_s"], 55.0)
        self.assertIsNone(limit.speeds(None))

    def test_the_parts_add_up_to_the_benchmark(self) -> None:
        pace = {"usual": 58.0, "early": 55.0}
        for more in ({}, {"pace": pace}):
            parts = self.parts(run(), **more)
            self.assertAlmostEqual(sum(p["ms"] for p in parts.values()), 60.0)
        self.assertAlmostEqual(parts["pause"]["ms"], 2.0)
        self.assertAlmostEqual(parts["context"]["ms"], 3.0)
        # Half of the 500 tokens is read on average, on top of 1000.
        self.assertAlmostEqual(
            parts["context"]["limits"][1], parts["attention"]["limits"][1] / 4
        )

    def test_attention_reads_every_key_and_value_once(self) -> None:
        once = 1000 * KV / 500 / GB
        # Two heads on four cards: each is read twice.
        self.assertAlmostEqual(self.parts(run())["attention"]["limits"][0], once / 4)
        self.assertAlmostEqual(self.parts(run())["attention"]["limits"][1], once / 2)
        for plan in (Plan(2, 2), Plan(1, 1, 4), Plan(1, 4)):
            with self.subTest(plan):
                target = run(plan, ("dp all_gather", "dp reduce_scatter"))
                machine, layout = self.parts(target)["attention"]["limits"]
                self.assertAlmostEqual(machine, once / 4)
                self.assertAlmostEqual(layout, once / 4)

    def test_pipelines_and_replicas_read_the_matrices_again(self) -> None:
        # 2048 x 1024 on each of four cards is a quarter of a matrix of 2048 x 4096.
        once = 1000 * 4 * 2048 * 4096 * 2 / 500 / GB
        self.assertAlmostEqual(self.parts(run())["gemm"]["limits"][1], once / 4)
        for plan in (Plan(1, 4), Plan(1, 1, 4)):
            target = run(plan, ("dp all_gather", "dp reduce_scatter"))
            machine, layout = self.parts(target)["gemm"]["limits"]
            self.assertAlmostEqual(machine, once / 4)
            self.assertAlmostEqual(layout, once)

    def test_transfers_follow_the_exchanges_that_were_found(self) -> None:
        tokens = 64 * 2048 * 2
        reduce = 1000 * 4 * 2 * 2 * 3 / 4 * tokens / 50 / GB
        self.assertAlmostEqual(self.parts(run())["transfer"]["limits"][1], reduce)
        target = run(Plan(1, 1, 4), ("dp all_gather", "dp reduce_scatter"))
        # Each replica has a quarter of the tokens and needs those of the other three.
        swap = 1000 * 4 * 2 * 3 / 4 * tokens / 50 / GB
        self.assertAlmostEqual(self.parts(target)["transfer"]["limits"][1], swap)
        target["meta"]["exchanges"] = {"layer": None}
        self.assertIsNone(self.parts(target)["transfer"]["limits"])

    def test_what_has_no_sound_limit_says_so(self) -> None:
        self.assertIsNone(self.parts(run())["experts"]["limits"])
        self.assertEqual(self.parts(run())["idle"]["limits"], (0.0, 0.0))

    def test_requests_that_waited_for_the_cache_do_not_count(self) -> None:
        load = {"runtime": {"kv_blocked": 0.5, "preemptions": 2, "running": 32.0}}
        target = run(Plan(2, 2), facts=load)
        full, free = self.parts(target), self.parts(run(Plan(2, 2)))
        self.assertAlmostEqual(
            full["attention"]["limits"][0], free["attention"]["limits"][0] / 2
        )

    def test_a_trace_unlike_the_benchmark_is_marked(self) -> None:
        traced = 64 * 0.85
        near, far = ({"usual": x, "early": x} for x in (traced, 1.2 * traced))
        self.assertTrue(limit.gap(run(), run(), SPEED, pace=near)["typical"])
        self.assertFalse(limit.gap(run(), run(), SPEED, pace=far)["typical"])
        target = copy.deepcopy(run())
        target["phases"]["decode"]["per_token"] = None
        self.assertIsNone(limit.gap(run(), target, SPEED))


if __name__ == "__main__":
    unittest.main()
