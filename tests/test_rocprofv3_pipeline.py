"""Two independent captures of a graph with repeated kernel names."""

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from vap.pipelines.rocprofv3_pipeline import Rocprofv3Pipeline


class GraphReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / "source.json.gz"
        self.kernels = self.root / "kernel_trace.csv"
        self.counters = self.root / "counter_collection.csv"
        self.events = []
        self.rows = []
        self.pmc = []
        for launch in (1, 2):
            self.events.append(
                dict(
                    cat="hip_runtime",
                    ph="X",
                    name="hipGraphLaunch",
                    args={"correlation": launch},
                )
            )
            for slot, name in enumerate(("add", "mul", "add")):
                t = launch * 100 + slot * 10
                self.events.append(
                    dict(
                        cat="kernel",
                        ph="X",
                        ts=t,
                        dur=2,
                        name=name + ".kd",
                        args={"stream": 3, "device": 0, "correlation": launch},
                    )
                )
                identity = dict(
                    Agent_Id="Agent 2",
                    Dispatch_Id=t + 1000,
                    Correlation_Id=launch + 30,
                    Queue_Id=5,
                    Kernel_Name=name,
                    Start_Timestamp=t * 1000,
                    End_Timestamp=t * 1000 + 1300,
                )
                grid = 128 if slot == 2 else 512
                self.rows.append(
                    dict(
                        **identity,
                        Grid_Size_X=grid,
                        Grid_Size_Y=1,
                        Grid_Size_Z=1,
                        Workgroup_Size_X=64,
                        Workgroup_Size_Y=1,
                        Workgroup_Size_Z=1,
                        VGPR_Count=16,
                    )
                )
                self.pmc.append(
                    dict(
                        **identity,
                        Grid_Size=grid,
                        Workgroup_Size=64,
                        Counter_Name="SQ_WAVES",
                        Counter_Value=grid // 32,
                        Process_Id=12,
                    )
                )
        self.write_trace(self.trace)

    def write_trace(self, path, rank=1):
        with gzip.open(path, "wt") as f:
            json.dump(dict(traceEvents=self.events, distributedInfo=dict(rank=rank)), f)

    def write_csv(self, path, rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def run_match(self, with_pmc=True):
        self.write_csv(self.kernels, self.rows[::-1])
        self.write_csv(self.counters, self.pmc)
        return Rocprofv3Pipeline(
            self.trace, 7, 1, self.kernels, counters=self.counters if with_pmc else None
        ).run_pipeline()

    def test_second_same_name_after_warmup_and_queue_renumbering(self):
        self.rows.append(dict(self.rows[0], Dispatch_Id=1, Correlation_Id=1))
        self.rows.append(dict(self.rows[1], Dispatch_Id=2, Queue_Id=6))
        result = self.run_match()
        self.assertEqual(result["occurrence"], 2)
        self.assertEqual(result["source_launch"], 2)
        self.assertEqual(result["match"]["id"], 1220)
        self.assertEqual(result["match"]["duration_us"], 1.3)
        self.assertEqual(result["match"]["geometry"]["Grid_Size"], [128, 1, 1])
        self.assertEqual(result["match"]["counters"], {"SQ_WAVES": 4})
        self.assertEqual(result["slot_profile"]["dispatch_ids"], [1120, 1220])
        self.assertEqual(
            result["slot_profile"]["counter_summary"]["SQ_WAVES"]["median"], 4
        )

    def test_torch_replay_rank_and_identical_file(self):
        replay = self.root / "replay.json.gz"
        self.write_trace(replay)
        tool = Rocprofv3Pipeline(self.trace, 7, 1, replay)
        self.assertEqual(tool.run_pipeline()["match"]["id"], 7)
        self.write_trace(replay, 2)
        with self.assertRaisesRegex(ValueError, "Rank"):
            tool.run_pipeline()
        with self.assertRaisesRegex(ValueError, "separate"):
            Rocprofv3Pipeline(self.trace, 7, 1, self.trace).run_pipeline()

    def test_missing_and_zero_are_not_interchangeable(self):
        self.assertEqual(self.run_match(False)["match"]["counter_quality"], "missing")
        self.pmc[-1]["Counter_Value"] = 0
        self.assertEqual(self.run_match()["match"]["counter_quality"], "all_zero")
        self.pmc.pop()
        self.assertEqual(self.run_match()["slot_profile"]["missing"], 1)

    def test_changed_sequence_is_unresolved(self):
        self.rows[1]["Kernel_Name"] = "different"
        self.assertIsNone(self.run_match(False)["match"])

    def test_missing_launch_is_unresolved(self):
        self.rows = self.rows[3:]
        self.assertIsNone(self.run_match(False)["match"])

    def test_indistinguishable_queues_are_unresolved(self):
        self.rows.extend(
            [
                dict(x, Queue_Id=7, Dispatch_Id=x["Dispatch_Id"] + 11)
                for x in self.rows[:3]
            ]
        )
        r = self.run_match(False)
        self.assertIn("indistinguishable", r["reason"])
        self.assertIsNone(r["match"])

    def test_unrelated_capture_and_invalid_values_are_rejected(self):
        for patch in [
            dict(End_Timestamp=999999),
            dict(Counter_Value="nan"),
            dict(Grid_Size=1024),
            dict(Process_Id=13),
        ]:
            with self.subTest(patch=patch):
                saved = self.pmc[-1]
                self.pmc[-1] = dict(saved, **patch)
                with self.assertRaises(ValueError):
                    self.run_match()
                self.pmc[-1] = saved

    def test_duplicate_counter_or_dispatch_is_rejected(self):
        self.pmc.append(self.pmc[0])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            self.run_match()
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.run_match(False)

    def test_bad_source_or_multiple_devices(self):
        self.rows[1]["Agent_Id"] = "Agent 3"
        with self.assertRaisesRegex(ValueError, "one GPU"):
            self.run_match(False)
        self.rows[1]["Agent_Id"] = "Agent 2"
        self.events[4]["name"] = "hipSomethingElse"
        self.write_trace(self.trace)
        with self.assertRaisesRegex(ValueError, "recorded graph"):
            self.run_match()
