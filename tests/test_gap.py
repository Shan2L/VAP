import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vap.analysis import attribution as ta
from vap.analysis import gap, run_facts
from vap.remote import driver


def header(tpot, itl, speed, **changes):
    bench = dict(output_tok_s=speed, ttft_ms_mean=1000.0, tpot_ms_mean=tpot)
    bench.update(itl_ms_median=itl, requests=8, generated=808)
    return (
        dict(
            bench=bench,
            concurrency=4,
            parallel="TP4",
            gpus=4,
            deployment={"image_tag": "x", "devices": ["/dev/dri/renderD1"]},
            facts={"runner": "V1"},
        )
        | changes
    )


def decode(a, b):
    rounds = {
        side: {c: 1000.0 * values.get(c, 0) for c in ta.CATEGORIES}
        for side, values in (("a", a), ("b", b))
    }
    return {"round": rounds, "collectives": []}


class GapBillTests(unittest.TestCase):
    def setUp(self):
        # 101 tokens per request: 1000 + 100 * 10 ms for 4 requests at a time.
        self.a = header(10.0, 9.0, 4 * 101 / 2.0)
        self.b = header(20.0, 18.0, 4 * 101 / 3.0)
        self.decode = decode(
            {"moe": 5, "comm_xfer": 3}, {"moe": 6, "comm_xfer": 10, "idle": 1}
        )

    def test_lines_add_up_to_the_timed_gap(self):
        bill = gap.build(self.a, self.b, self.decode)
        self.assertTrue(bill["closed"])
        self.assertAlmostEqual(bill["requests"]["b"]["closure"], 1.0)
        self.assertEqual(bill["gap_ms"], 10.0)
        self.assertAlmostEqual(sum(line["delta"] for line in bill["lines"]), 10.0)
        self.assertEqual(bill["lines"][0]["key"], "comm_xfer")
        last = bill["lines"][-1]
        self.assertEqual((last["key"], last["a"], last["b"]), ("unexplained", 1, 1))
        self.assertEqual(bill["covered"], 1.0)

    def test_unsteady_load_is_flagged(self):
        self.b["bench"]["output_tok_s"] /= 2
        bill = gap.build(self.a, self.b, self.decode)
        self.assertFalse(bill["closed"])
        self.assertIn("**Warning:**", "\n".join(gap.markdown(bill)))

    def test_no_bill_without_timing_or_decode_steps(self):
        self.assertIsNone(gap.build(self.a, self.b, None))
        del self.b["bench"]["itl_ms_median"]
        self.assertIsNone(gap.build(self.a, self.b, self.decode))
        self.assertEqual(gap.markdown(None), [])

    def test_every_different_setting_is_listed_once(self):
        self.b["facts"] = {"runner": "V2"}
        self.b["deployment"] = {
            "image_tag": "y",
            "devices": ["/dev/dri/renderD2"],
            "runner": "1",
            "env.SECRET": "digest",
            "-tp": "digest",
        }
        rows = {row["key"]: row for row in gap.factors(self.a, self.b)}
        self.assertEqual(set(rows), {"image_tag", "devices", "runner", "environment"})
        self.assertEqual(rows["devices"]["b"], ["renderD2"])
        self.assertEqual(
            rows["environment"], {"key": "environment", "names": ["SECRET"]}
        )

    def test_card_order_is_not_a_difference(self):
        cards = ["/dev/dri/renderD2", "/dev/dri/renderD1"]
        self.a["deployment"]["devices"] = cards
        self.b["deployment"]["devices"] = cards[::-1]
        self.assertEqual(gap.factors(self.a, self.b), [])


class KernelFamilyTests(unittest.TestCase):
    def test_moe_and_linear_attention_have_their_own_family(self):
        for name, kind in (
            ("fused_moe_kernel.kd", "moe"),
            ("void vllm::moe::moe_align_block_size_kernel<int>(int const*)", "moe"),
            ("fused_recurrent_gated_delta_rule_packed_decode_kernel", "linear"),
            ("_causal_conv1d_update_kernel", "linear"),
            ("_fwd_kernel.kd", "attention"),
            ("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", "linear"),
            ("triton_red_fused_add_rms_norm_moe_forward_shared_2", "other"),
            ("triton_poi_fused_mul_pow_rocm_unquantized_gemm_rsqrt_silu_", "other"),
            ("void at::native::reduce_kernel<128, 4>", "other"),
        ):
            self.assertEqual(ta.classify_kernel(name), kind, name)
        self.assertEqual(set(ta.COMPUTE) - set(ta.CATEGORIES), set())


class EfficiencyTests(unittest.TestCase):
    def run_of(self, tp, us):
        values = {c: float(us if c == "gemm" else 0) for c in ta.CATEGORIES}
        phase = dict(steps=2, sequences_per_step=8, segments=[], segment_stage={})
        phase.update(mean={ta.STEP_KEY: values}, per_rank={ta.STEP_KEY: {"0": values}})
        meta = {"world_size": tp, "topology": {"tp": tp}}
        return {"meta": meta, "phases": {"decode": phase}}

    def test_direction_does_not_change_scaling_efficiency(self):
        small, large = self.run_of(4, 100), self.run_of(8, 80)
        for pair in ((small, large), (large, small)):
            phase = ta.compare(*pair)["phases"]["decode"]
            self.assertAlmostEqual(phase["scaling_efficiency"], 0.625)


class RunFactTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_reads_software_and_cards(self):
        (self.folder / "vllm_deploy.log").write_text(
            "INFO [api_utils.py:347]  version 0.32.1.dev0+g5\n"
            "INFO [pynccl.py:148] vLLM is using nccl==2.32.3\n"
            "INFO [gpu_model_runner.py:5039] Starting to load model\n"
            "INFO GPU KV cache size: 1,472,445 tokens\n"
            "WARNING Using default MoE config. Performance might be sub-optimal!\n"
        )
        (self.folder / run_facts.HARDWARE).write_text('[{"node": "renderD1"}]')
        facts = run_facts.read(self.folder)
        self.assertEqual(facts["vllm"], "0.32.1.dev0+g5")
        self.assertEqual((facts["rccl"], facts["runner"]), ("2.32.3", "V1"))
        self.assertEqual(facts["kv_tokens"], 1472445)
        self.assertTrue(facts["default_moe_config"])
        self.assertEqual(facts["cards"], [{"node": "renderD1"}])

    def test_the_only_runner_of_new_versions_is_v2(self):
        log = "INFO [gpu_worker.py:9] a\nINFO [model_runner.py:462] Model loading took 8 GiB\n"
        (self.folder / "vllm_deploy.log").write_text(log)
        self.assertEqual(run_facts.read(self.folder)["runner"], "V2")

    def test_missing_files_give_no_facts(self):
        self.assertEqual(run_facts.read(self.folder), {})

    @unittest.skipIf(os.name == "nt", "the driver only runs inside Linux containers")
    def test_slowest_hop_under_load_is_recorded(self):
        port = self.folder / "sys" / "port"
        card = port / "0000:23:00.0"
        (card / "hwmon" / "hwmon3").mkdir(parents=True)
        for path, speed, width in ((port, "16.0", 8), (card, "32.0", 16)):
            (path / "current_link_speed").write_text(speed + " GT/s PCIe\n")
            (path / "current_link_width").write_text(f"{width}\n")
        (card / "numa_node").write_text("0\n")
        for name, value in (
            ("power1_average", 250e6),
            ("power1_cap", 300e6),
            ("freq1_input", 2.4e9),
        ):
            (card / "hwmon" / "hwmon3" / name).write_text(f"{value:.0f}\n")
        drm, dev = self.folder / "drm", self.folder / "dev"
        dev.mkdir()
        (dev / "renderD131").touch()
        (drm / "renderD131").mkdir(parents=True)
        (drm / "renderD131" / "device").symlink_to(card, target_is_directory=True)
        cards = driver.Cards(drm, dev)
        self.assertFalse(cards.sample())
        (port / "current_link_speed").write_text("2.5 GT/s PCIe\n")
        cards.sample()
        with patch.object(driver, "OUT", self.folder):
            cards.save()
        saved = json.loads((self.folder / "hardware.json").read_text())[0]
        self.assertEqual((saved["link_gt_s"], saved["link_width"]), (16.0, 8))
        self.assertEqual((saved["power_w"], saved["power_cap_w"]), (250.0, 300.0))
        self.assertEqual((saved["mhz"], saved["pci"]), (2400.0, "0000:23:00.0"))


if __name__ == "__main__":
    unittest.main()
