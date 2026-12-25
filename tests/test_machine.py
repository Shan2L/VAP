import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from vap.analysis import attribution as ta
from vap.analysis import comm_model
from vap.remote import machine

KIB = 1024


def ring(op, cards, size, latency=5.0, bandwidth=20000.0):
    volume, rounds = comm_model.PRIMITIVES[op]
    return rounds(cards) * latency + volume(cards) * size / bandwidth


def profile(op="all_reduce", counts=(2, 4, 8), sizes=(4 * KIB, 256 * KIB, 4096 * KIB)):
    rows = {str(p): [[s, ring(op, p, s)] for s in sizes] for p in counts}
    return {"collectives": {op: rows}}


class CommunicationModelTests(unittest.TestCase):
    def test_fit_recovers_latency_and_bandwidth_of_every_primitive(self):
        for op in comm_model.PRIMITIVES:
            with self.subTest(op):
                result = comm_model.check(profile(op), op)
                self.assertAlmostEqual(result["latency_us"], 5.0)
                self.assertAlmostEqual(result["gb_s"], 20.0)
                self.assertLess(result["worst_error"], 1e-6)

    def test_measured_sizes_are_returned_and_others_interpolated(self):
        data = profile()
        low, middle, high = (
            comm_model.time_us(data, "all_reduce", 4, n * KIB) for n in (4, 64, 256)
        )
        self.assertAlmostEqual(low, ring("all_reduce", 4, 4 * KIB))
        self.assertTrue(low < middle < high)

    def test_ratio_names_its_basis(self):
        size = 256 * KIB
        expected = ring("all_reduce", 8, size) / ring("all_reduce", 4, size)
        for counts, basis in (((2, 4, 8), "measured"), ((2, 4), "fit")):
            value, found = comm_model.ratio(
                "all_reduce", 4, 8, size, profile(counts=counts)
            )
            self.assertAlmostEqual(value, expected)
            self.assertEqual(found, basis)
        value, found = comm_model.ratio("all_reduce", 4, 8)
        self.assertAlmostEqual(value, 7 / 6)
        self.assertEqual(found, "ring")
        self.assertEqual(comm_model.ratio("all_reduce", 1, 8), (None, None))

    def test_no_prediction_without_measurements(self):
        self.assertIsNone(comm_model.time_us({}, "all_reduce", 4, KIB))
        self.assertIsNone(comm_model.check({}, "all_reduce"))


class ReferenceTests(unittest.TestCase):
    def run_of(self, tp, **shape):
        phase = {
            "step_names": {
                "execute_context_0(0)_generation_64(64)": 3,
            },
            "collectives": [
                dict(dim="tp", op="all_reduce", count_per_step=81, xfer_us_mean=60)
            ],
        }
        meta = {"topology": {"tp": tp}, "world_size": tp, "model_shape": shape}
        return {"meta": meta, "phases": {"decode": phase}}

    def test_transfers_follow_the_machine_when_the_message_size_is_known(self):
        shape = dict(hidden_size=2048, dtype_bytes=2)
        runs = self.run_of(4, **shape), self.run_of(8, **shape)
        scale, basis = ta.communication_scale(*runs, "decode", profile())
        size = 64 * 2048 * 2
        expected = ring("all_reduce", 8, size) / ring("all_reduce", 4, size)
        self.assertAlmostEqual(scale, expected)
        self.assertEqual(basis, "measured")

    def test_transfers_follow_the_ring_otherwise(self):
        scale, basis = ta.communication_scale(
            self.run_of(4), self.run_of(8), "decode", profile()
        )
        self.assertAlmostEqual(scale, 7 / 6)
        self.assertEqual(basis, "ring")

    def test_one_card_gives_no_communication_reference(self):
        one, two = self.run_of(1), self.run_of(2)
        self.assertEqual(ta.communication_scale(one, two, "decode"), (None, None))
        self.assertEqual(ta.communication_scale(two, one, "decode"), (0.0, None))


class MachineTests(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(machine.runtime_paths, "VAP_HOME", home))
        self.cards = [f"/dev/dri/renderD{n}" for n in (128, 129)]

    def measure(self, reply, checks=(), image=None):
        with (
            patch.object(machine.ssh, "resolve", return_value="box"),
            patch.object(machine.pipeline, "check", return_value=list(checks)) as check,
            patch.object(machine.ssh, "run", return_value=reply) as run,
            patch.object(machine, "_bundle", return_value=b"files"),
            patch.object(machine.Path, "is_file", return_value=True),
        ):
            if image:
                return machine.measure_image("alias", image, self.cards), run, check
            return machine.measure("alias", self.cards), run, check

    def reply(self):
        return b"noise\nVAP_PROBE " + json.dumps(profile()).encode() + b"\n"

    def test_hardware_test_needs_no_image(self):
        saved, run, check = self.measure(self.reply())
        self.assertEqual(check.call_args.args, ("box", None, self.cards))
        self.assertNotIn("docker", run.call_args.args[1])
        self.assertEqual(machine.state("box", self.cards[:1]), saved)
        self.assertIsNone(machine.state("other", self.cards))
        self.assertIsNone(machine.state("box", ["/dev/dri/renderD135"]))
        self.assertIsNone(machine.find("box", "vllm:1", self.cards))

    def test_an_image_check_says_nothing_about_the_hardware(self):
        saved, run, _ = self.measure(self.reply(), image="vllm:1")
        self.assertEqual(run.call_args.args[0], "box")
        self.assertEqual(machine.find("box", "vllm:1", self.cards[:1]), saved)
        self.assertIsNone(machine.find("box", "vllm:2", self.cards))
        self.assertIsNone(machine.state("box", self.cards))
        # Tests from before the split ran inside an image.
        path = next(machine.folder().glob("*.json"))
        old = json.loads(path.read_text(encoding="utf-8"))
        del old["kind"]
        path.write_text(json.dumps(old), encoding="utf-8")
        self.assertIsNone(machine.state("box", self.cards))
        self.assertEqual(machine.find("box", "vllm:1", self.cards), old)

    def test_busy_cards_or_no_result_raise(self):
        with self.assertRaisesRegex(RuntimeError, "占用"):
            self.measure(b"", [dict(ok=False, name="卡", message="被占用")])
        with self.assertRaisesRegex(RuntimeError, "没有返回"):
            self.measure(b"noise\n")

    def test_container_gets_only_the_chosen_cards_and_removes_itself(self):
        args = machine.command("vllm:1", self.cards)
        given = [args[i + 1] for i, a in enumerate(args) if a == "--device"]
        self.assertEqual(given, ["/dev/kfd", *self.cards])
        self.assertIn("--rm", args)
        names = ("driver.py", "probe.py", "rules.py")
        with tarfile.open(fileobj=BytesIO(machine._bundle(*names))) as tar:
            self.assertEqual(tuple(tar.getnames()), names)

    @unittest.skipIf(os.name == "nt", "the launcher only runs on Linux")
    def test_launcher_runs_the_test_and_leaves_nothing(self):
        def pack(files, mode):
            stream = BytesIO()
            with tarfile.open(fileobj=stream, mode=mode) as tar:
                for name, data in files.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, BytesIO(data))
            return stream.getvalue()

        script = (
            b"import sys, pathlib; print(pathlib.Path(__file__).parent, sys.argv[1])"
        )
        script += b"\nprint((pathlib.Path(__file__).parent / 'tool').read_text())"
        files = {
            "bench/bench.py": script,
            "bench/kit.tar.xz": pack({"tool": b"T"}, "w:xz"),
        }
        done = subprocess.run(
            [sys.executable, "-c", machine.LAUNCH, "{}"],
            input=pack(files, "w"),
            capture_output=True,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        place, tool = done.stdout.decode().split("\n")[:2]
        self.assertEqual((place.split()[1], tool), ("{}", "T"))
        self.assertFalse(Path(place.split()[0]).exists())

    def test_hardware_report(self):
        card = dict(name="Card", memory_gb_s=720.0, check=None)
        bench = dict(peak_tops={"bf16": [111.0]}, dram_gb_s=[[0, 0, 250.0]])
        bench.update(transfers=None, disk=None, failed={"transfer": "timed out"})
        data = dict(host="box", measured="now", order=["0000:03"], compute=[card])
        text = machine.report(data | dict(bench=bench))
        for part in ("0000:03  Card  显存 720", "bf16", "未测 transfer：timed out"):
            self.assertIn(part, text)

    def test_image_report_lists_cards_copies_and_collectives(self):
        card = dict(gemm_tflops=88, decode_gemm_tflops=46, memory_gb_s=720)
        card.update(launch_us=3, host_to_card_gb_s=27, small_gemm_us=[[16, 18.5]])
        data = profile() | dict(
            host="box", image="vllm:1", measured="now", order=["0000:03"]
        )
        data |= dict(compute=[card], copy_gb_s=[[None]])
        text = machine.image_report(data, None)
        self.assertIn("0000:03", text)
        self.assertIn("N16=18.5", text)
        self.assertIn("all_reduce  拟合：每条消息 5.0 us，带宽 20.0 GB/s", text)


if __name__ == "__main__":
    unittest.main()
