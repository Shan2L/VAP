import importlib.util
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vap.analysis import hardware
from vap.remote import machine

FOLDER = Path(machine.__file__).with_name("bench")
spec = importlib.util.spec_from_file_location("bench", FOLDER / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def copies(speed):
    places = ["C0", "C1", "G0", "G1", "G2", "G3"]
    table = {a: {b: speed(a, b) for b in places if a != b} for a in places}
    return {"places": places, "gb_s": table, "sweep": {}}


def profile(**changes):
    order = [f"0000:0{i}:00.0" for i in range(4)]
    cards = [{"pci": p, "node": f"renderD{128 + i}"} for i, p in enumerate(order)]
    data = {"peak_tops": {"bf16": [170.0] * 4}, "transfers": copies(lambda a, b: 28.0)}
    data["dram_gb_s"] = [[0, 0, 240.0], [0, 1, 130.0], [1, 0, 120.0], [1, 1, 250.0]]
    return {"order": order, "cards": cards, "bench": data | changes}


def found(data):
    return [(row["kind"], row["nodes"]) for row in hardware.faults(data)]


class PlanTests(unittest.TestCase):
    def test_every_pair_once_then_sizes_with_the_dma_engine(self):
        places, host, peers, lone = bench.tests(2, 4)
        self.assertEqual((len(places), lone), (6, []))
        self.assertEqual(len(host), 2 + 2 * 2 * 4 + 2 * len(bench.SWEEP))
        self.assertEqual(len(peers), 4 * 3 + 2 * len(bench.SWEEP))
        lines = {test: bench.line(*test, 8) for test in host + peers}
        big = 64 * bench.MIB, False
        self.assertEqual(lines["C0", "C1", *big], "-1 (C0->C0->C1 8 67108864)")
        self.assertRegex(lines["C1", "G2", *big], r"^-1 \(C1->G2->G2 48 ")
        # The target card is kept awake by a copy of its own.
        self.assertRegex(lines["G0", "G3", *big], r"^-2 \(G0->G0->G3 .*\(G3->G3->G3 ")
        self.assertEqual(lines["C0", "G0", 4096, True], "-1 (C0->D0->G0 1 4096)")

    def test_one_card_has_no_card_to_card_sizes(self):
        _, host, peers, _ = bench.tests(1, 1)
        self.assertEqual((len(host), peers), (2 + 2 * len(bench.SWEEP), []))

    def test_cards_without_direct_access_are_left_out(self):
        _, host, peers, lone = bench.tests(1, 3, set())
        self.assertEqual((len(host), peers), (6 + 2 * len(bench.SWEEP), []))
        self.assertEqual(len(lone), 6)
        _, _, peers, lone = bench.tests(1, 3, {(0, 2), (2, 0), (0, 1)})
        self.assertEqual({test[:2] for test in peers}, {("G0", "G2"), ("G2", "G0")})
        self.assertEqual(len(lone), 4)

    def test_direct_access_is_read_from_the_driver(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for node, minor in enumerate((0, 128, 129, 130)):
            (root / str(node)).mkdir()
            text = f"drm_render_minor {minor}\n"
            (root / str(node) / "properties").write_text(text)
        nodes = ["renderD129", "renderD128"]
        self.assertIsNone(bench.direct(nodes, root))
        for a, b, kind in ((1, 0, "io"), (1, 2, "p2p"), (2, 1, "p2p"), (2, 3, "p2p")):
            link = root / str(a) / f"{kind}_links" / str(b)
            link.mkdir(parents=True)
            (link / "properties").write_text(f"type 2\nnode_from {a}\nnode_to {b}\n")
        self.assertEqual(bench.direct(nodes, root), {(0, 1), (1, 0)})

    def test_failed_copies_between_cards_keep_the_others(self):
        def call(name, path=None, **_):
            if not path:
                return "1 configured CPU NUMA node\n2 GPU device(s)\n"
            lines = path.read_text().splitlines()
            if "G0->G0->G1" in lines[0]:
                raise RuntimeError("no access")
            return "Transfer 0 | 26.0 GB/s |\n" * len(lines)

        failed = {}

        def attempt(name, action):
            try:
                return action()
            except RuntimeError as error:
                failed[name] = str(error)

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with (
            patch.object(bench, "HERE", folder),
            patch.object(bench, "direct", return_value=None),
        ):
            found = bench.transfers(Mock(call=call), attempt)
        self.assertEqual(found["gb_s"]["C0"], {"G0": 26.0, "G1": 26.0})
        self.assertEqual(
            (found["gb_s"]["G0"], failed), ({"C0": 26.0}, {"peers": "no access"})
        )

    def test_only_the_first_copy_of_a_test_is_read(self):
        text = (
            "Test 1:\n  Executor: GPU 00 │  26.1 GB/s │\n"
            "     Transfer 0    │  26.755 GB/s │   2.508 ms │\n"
            "     Transfer 1    │ 312.699 GB/s │   0.215 ms │\n"
            "Test 2:\n     Transfer 0    |  14.100 GB/s |\n"
        )
        self.assertEqual(bench.speeds(text), [26.755, 14.1])


MOUNTS = """22 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw
40 22 0:52 / /data rw,relatime shared:2 - nfs4 box:/share rw,addr=10.0.0.1
41 22 0:52 /qwen /vap-weights ro,relatime - nfs4 box:/share rw
42 22 8:1 / /vap rw - xfs /dev/sda1 rw
"""


class DiskTests(unittest.TestCase):
    def test_the_innermost_mount_holds_the_weights(self):
        self.assertEqual(
            bench.mounted("/vap-weights", MOUNTS), ("nfs4", "box:/share", "0:52")
        )
        self.assertEqual(bench.mounted("/home", MOUNTS)[2], "259:2")

    @unittest.skipIf(os.name == "nt", "the benchmark only runs inside Linux containers")
    def test_drive_behind_a_volume_on_a_partition(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        part = root / "block/nvme0n1/nvme0n1p3"
        volume = root / "block/dm-0"
        for folder in (part, volume / "slaves", root / "dev"):
            folder.mkdir(parents=True)
        (part / "partition").write_text("3\n")
        (part / "dev").write_text("259:3\n")
        (volume / "slaves/nvme0n1p3").symlink_to(part)
        (root / "dev/259:3").symlink_to(part)
        (root / "dev/253:0").symlink_to(volume)
        self.assertEqual(bench.drives("253:0", root / "dev"), ["nvme0n1"])
        self.assertEqual(bench.drives("0:52", root / "dev"), [])

    @unittest.skipIf(os.name == "nt", "the benchmark only runs inside Linux containers")
    def test_reading_leaves_the_file_unchanged(self):
        file = (
            Path(self.enterContext(tempfile.TemporaryDirectory(dir="/var/tmp"))) / "w"
        )
        file.write_bytes(bytes(range(256)) * 4096 * 32)
        before = file.stat().st_mtime_ns, file.read_bytes()
        self.assertGreater(bench.read_speed(file, 2, seconds=0.2), 0)
        self.assertEqual((file.stat().st_mtime_ns, file.read_bytes()), before)

    def test_small_folders_are_not_measured(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / "config.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "256 MiB"):
            bench.disk(folder)


class FaultTests(unittest.TestCase):
    def test_a_healthy_machine_has_none(self):
        self.assertEqual(found(profile()), [])
        # Two sockets: pairs across them are slower on every card.
        across = lambda a, b: 55.0 if (a in "G0G1") == (b in "G0G1") else 40.0
        self.assertEqual(found(profile(transfers=copies(across))), [])

    def test_a_slow_card_is_named_for_every_direction(self):
        slow = copies(lambda a, b: 14.0 if "G2" in (a, b) else 28.0)
        rows = hardware.faults(profile(transfers=slow))
        self.assertEqual({row["nodes"][0] for row in rows}, {"renderD130"})
        self.assertEqual(len(rows), 4)
        self.assertIn("CPU 到卡", rows[0]["text"])

    def test_missing_direct_access_is_not_a_fault(self):
        data = copies(lambda a, b: 28.0)
        for a in ("G0", "G1", "G2", "G3"):
            data["gb_s"][a] = {"C0": 28.0, "C1": 28.0}
        data = profile(transfers=data)
        self.assertEqual(found(data), [])
        self.assertEqual(hardware.pair_gb_s(data), {})
        self.assertIsNone(hardware.ring_gb_s(data, ["renderD128", "renderD129"]))

    def test_peak_and_host_memory(self):
        weak = profile(peak_tops={"bf16": [170.0, 170.0, 120.0, 170.0]})
        self.assertEqual(found(weak), [("peak", ["renderD130"])])

    def test_slow_memory_and_a_disturbed_cpu_differ(self):
        rows = [[0, 0, 120.0], [0, 1, 130.0], [1, 0, 60.0], [1, 1, 250.0]]
        self.assertEqual(found(profile(dram_gb_s=rows)), [("dram", ["主存 0"])])
        rows = [[0, 0, 167.0], [0, 1, 108.0], [1, 0, 121.0], [1, 1, 252.0]]
        self.assertEqual(found(profile(dram_gb_s=rows)), [("cpu_memory", ["CPU 0"])])

    def test_results_of_the_older_test_still_work(self):
        data = profile()
        del data["bench"]
        self.assertEqual(found(data), [])
        self.assertIsNone(hardware.copies(data))


class KitTests(unittest.TestCase):
    ABOUT = {"gfx11": "gfx1100 gfx1101", "gfx12": "gfx1200 gfx1201"}

    def test_only_types_every_card_has(self):
        self.assertIn("fp8", bench.usable(["gfx1201", "gfx1200"], self.ABOUT))
        self.assertNotIn("fp8", bench.usable(["gfx1201", "gfx1100"], self.ABOUT))
        with self.assertRaisesRegex(SystemExit, "gfx942"):
            bench.usable(["gfx1100", "gfx942"], self.ABOUT)

    def test_health_lines(self):
        line = "0000:63:00.0|728.8|3000|0|bc25|2|38|AMD Radeon Pro W7900\n"
        kit = Mock(call=Mock(return_value=line))
        (card,) = bench.health(kit)
        self.assertEqual((card["pci"], card["memory_gb_s"]), ("0000:63:00.0", 728.8))
        self.assertEqual(
            (card["check"]["wrong"], card["check"]["memory_errors"]), (0, 2)
        )

    def start(self, access=True, imported=0, ids="ab12"):
        done = Mock(returncode=imported, stdout="ok", stderr="")
        self.enterContext(patch.object(bench.os, "access", return_value=access))
        self.enterContext(patch.object(bench.Kit, "unique", return_value=ids))
        run = self.enterContext(
            patch.object(bench.subprocess, "run", return_value=done)
        )
        return bench.Kit(["renderD128", "renderD130"]), run

    def test_programs_start_with_their_own_loader_and_libraries(self):
        foreign = {"LD_LIBRARY_PATH": "/bad", "HSA_TOOLS_LIB": "x", "PATH": "/bin"}
        with patch.dict(bench.os.environ, foreign, clear=True):
            kit, run = self.start()
            kit.call("fp32")
        args, env = run.call_args.args[0], run.call_args.kwargs["env"]
        self.assertEqual(Path(args[0]).name, "loader")
        self.assertEqual(Path(args[2]).name, "lib")
        self.assertEqual(
            env, {"PATH": "/bin", "ROCR_VISIBLE_DEVICES": "GPU-ab12,GPU-ab12"}
        )

    def test_without_rights_an_empty_container_hands_over_the_cards(self):
        kit, run = self.start(access=False)
        kit.call("fp32")
        args = run.call_args.args[0]
        self.assertEqual(args[:3], ["docker", "run", "--rm"])
        self.assertIn("/dev/dri/renderD130", args)
        self.assertLess(args.index(bench.EMPTY), args.index(str(bench.HERE / "loader")))
        kit.close()
        self.assertEqual(run.call_args.args[0], ["docker", "rmi", bench.EMPTY])

    def test_neither_rights_nor_docker(self):
        with self.assertRaisesRegex(SystemExit, "render"):
            self.start(access=False, imported=1)


class PackageTests(unittest.TestCase):
    def test_archive_holds_the_source_and_its_license(self):
        with tarfile.open(next(FOLDER.glob("transferbench-*.tar.gz"))) as tar:
            names = tar.getnames()
        for name in ("LICENSE.md", "src/client/Client.cpp"):
            self.assertIn(name, names)

    @unittest.skipUnless(machine.KIT.is_file(), "the kit was not built")
    def test_kit_brings_every_program_and_library(self):
        with tarfile.open(machine.KIT) as tar:
            names = {name[2:] for name in tar.getnames()}
        wanted = {
            f"bin/{name}" for name in (*bench.TYPES, "health", "dram", "transfer")
        }
        wanted |= {"loader", "kit.json", "lib/libc.so.6", "lib/libstdc++.so.6"}
        self.assertLessEqual(wanted, names)
        self.assertTrue(any(name.startswith("lib/libamdhip64") for name in names))


if __name__ == "__main__":
    unittest.main()
