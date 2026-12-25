import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from test_hardware import NODES, profile
from vap.remote import machine
from vap.server import fabric, machine_test, settings, state

CARDS = [f"/dev/dri/{node}" for node in NODES]
BODY = {"host": "box", "devices": CARDS}


def measured(**changes):
    data = profile(slow=2)
    for card in data["compute"]:
        card.update(decode_gemm_tflops=1.0, launch_us=3.0, name="Card")
    return data | {"image": "rocm/vllm:1", "bench": {}} | changes


class MachineTestTests(unittest.TestCase):
    def setUp(self):
        self.release, self.error = threading.Event(), None
        self.enterContext(patch.dict(machine_test._STATE, clear=True))
        machine_test._STATE.update(running=False, error=None)
        self.enterContext(
            patch.object(machine_test.ssh, "resolve", side_effect=lambda name: name)
        )
        self.enterContext(patch.object(machine_test.machine, "measure", self.measure))
        self.state = self.enterContext(
            patch.object(machine_test.machine, "state", return_value=None)
        )
        self.addCleanup(self.finish)

    def measure(self, *args):
        self.asked = args
        self.release.wait(5)
        if self.error:
            raise RuntimeError(self.error)

    def finish(self):
        self.release.set()
        for thread in threading.enumerate():
            if thread is not threading.current_thread() and thread.daemon:
                thread.join(1)

    def test_one_test_at_a_time_and_no_experiment_meanwhile(self):
        self.assertTrue(machine_test.start(BODY)["running"])
        with self.assertRaisesRegex(RuntimeError, "正在测试"):
            machine_test.start(BODY | {"host": "other"})
        self.assertTrue(machine_test.running_on("box"))
        self.assertFalse(machine_test.running_on("other"))
        with (
            patch.object(state, "_run_host", return_value="box"),
            patch.object(state.subprocess, "Popen") as popen,
            self.assertRaisesRegex(RuntimeError, "机器测试"),
        ):
            state.start_vap_run(settings.DEFAULT_CONFIG_PATH)
        popen.assert_not_called()
        self.finish()
        self.assertFalse(machine_test.status(BODY)["running"])

    def test_an_experiment_on_the_same_machine_blocks_the_test(self):
        with patch.dict(settings.RUN_STATE, running=True, host="box"):
            with self.assertRaisesRegex(RuntimeError, "正在跑实验"):
                machine_test.start(BODY)
            self.assertTrue(machine_test.start(BODY | {"host": "other"})["running"])

    def test_a_failure_is_shown_for_that_machine_only(self):
        self.error = "GPU：renderD128 已被占用"
        machine_test.start(BODY)
        self.finish()
        self.assertIn("占用", machine_test.status(BODY)["error"])
        self.assertIsNone(machine_test.status(BODY | {"host": "other"})["error"])

    def test_the_result_of_the_selected_cards(self):
        machine_test.start(BODY)
        self.assertEqual(self.asked, ("box", CARDS, None))
        self.state.return_value = measured()
        found = machine_test.status(BODY)["result"]
        self.assertEqual([c["node"] for c in found["cards"]], NODES)
        self.assertEqual({f["kind"] for f in found["faults"]}, {"link"})

    def test_arguments_cannot_become_docker_options(self):
        for change in (
            {"devices": []},
            {"devices": ["/dev/dri/renderD128 -v /:/x"]},
            {"devices": ["/dev/sda"]},
            {"weights": "models/qwen"},
            {"weights": "/models/../etc"},
            {"weights": "/models,readonly=false"},
        ):
            with self.subTest(change), self.assertRaises(ValueError):
                machine_test.start(BODY | change)


class OverviewTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.folder = Path(folder)
        self.enterContext(patch.object(machine, "folder", return_value=self.folder))

    def store(self, name, day, count=4, host="box", **bench):
        data = measured(host=host, measured=f"2026-12-{day}", devices=CARDS[:count])
        for key in ("order", "cards", "compute"):
            data[key] = data[key][:count]
        if count < 4:
            data["pairs"] = {}
        text = json.dumps(data | {"bench": bench or None, "kind": "hardware"})
        (self.folder / f"{name}.json").write_text(text)

    def test_newest_value_of_every_part(self):
        disk = {"fs": "ext4", "gb_s": 6.0}
        dram = [[0, 0, 240.0], [1, 1, 80.0]]
        self.store("a", 21, peak_tops={"bf16": [170.0] * 4}, disk=disk, dram_gb_s=dram)
        self.store("b", 22, count=1, peak_tops={"bf16": [150.0]})
        self.store("c", 23, host="other", peak_tops={"bf16": [1.0] * 4})
        (self.folder / "broken.json").write_text("{")
        found = machine.overview("box")
        cards = found["cards"]
        self.assertEqual([cards[n]["peak"]["bf16"] for n in NODES[:2]], [150.0, 170.0])
        self.assertEqual(cards[NODES[0]]["measured"], "2026-12-22")
        self.assertTrue(cards[NODES[2]]["faults"])
        self.assertFalse(cards[NODES[1]]["faults"])
        self.assertEqual((found["disk"], found["dram"]), (disk, dram))
        self.assertEqual([f["nodes"] for f in found["slow_memory"]], [["主存 1"]])

    def test_testing_one_slow_card_alone_does_not_hide_its_fault(self):
        self.store("a", 21)
        self.store("b", 22, count=3)
        self.assertTrue(machine.overview("box")["cards"][NODES[2]]["faults"])
        data = json.loads((self.folder / "a.json").read_text())
        for key in ("order", "cards", "compute", "devices"):
            data[key] = data[key][2:3]
        data.update(measured="2026-12-24", pairs={})
        (self.folder / "c.json").write_text(json.dumps(data))
        card = machine.overview("box")["cards"][NODES[2]]
        self.assertEqual(card["measured"], "2026-12-24")
        self.assertTrue(card["faults"])

    def test_cards_without_direct_access_keep_their_other_speeds(self):
        places = ["C0", "G0", "G1", "G2", "G3"]
        cards = places[1:]
        speeds = {"C0": dict.fromkeys(cards, 26.0)} | {c: {"C0": 27.0} for c in cards}
        lone = [[a, b] for a in cards for b in cards if a != b]
        table = {"places": places, "gb_s": speeds, "sweep": {}, "no_direct": lone}
        self.store("a", 21, transfers=table)
        found = machine.overview("box")
        card = found["cards"][NODES[3]]
        self.assertEqual((card["to"], card["from"]), ({"0": 26.0}, {"0": 27.0}))
        self.assertEqual((found["copies"], len(found["no_direct"])), ({}, 12))

    def test_nothing_measured(self):
        found = machine.overview("box")
        self.assertEqual((found["cards"], found["disk"]), ({}, None))


class PartsTests(unittest.TestCase):
    def test_threads_and_memory_are_read_from_the_kernel_text(self):
        space = {}
        exec(fabric.PROBE, space)
        self.assertEqual(space["threads"]("0-31,64-95"), 64)
        text = "Node 0 MemTotal:       528089664 kB\n"
        self.assertEqual(space["kibibytes"](text, "MemTotal"), 528089664 * 1024)
        self.assertIsNone(space["kibibytes"]("", "MemTotal"))

    @unittest.skipUnless(Path("/proc/meminfo").exists(), "needs Linux")
    def test_this_machine(self):
        space = {}
        exec(fabric.PROBE, space)
        host = space["host"]()
        self.assertGreater(host["nodes"][0]["memory"], 2**28)
        self.assertGreater(host["nodes"][0]["threads"], 0)


if __name__ == "__main__":
    unittest.main()
