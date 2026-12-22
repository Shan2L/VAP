import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from windows import studio


class FakeNode:
    name = "sample"

    def __init__(self):
        self.calls = []
        self.busy = False
        self.swap = False
        self.run = None
        self.cfg = {
            "model_cfg": {"model_name": "test", "model_path": "/models"},
            "container_cfg": {
                "image_name": "rocm",
                "image_tag": "dev",
                "devices": [],
                "env_vars": {"TEST": "do-not-persist"},
            },
            "profiler_cfg": {"enable": True},
            "vllm_deploy_cfg": {"--tensor-parallel-size": 2},
            "vllm_bench_cfg": {"--dataset-name": "random"},
        }

    def discover(self, kind, root=""):
        if kind == "models":
            return [{"name": "test", "heads": 8}]
        return [
            dict(
                path="g" + str(i),
                accessible=True,
                total=2**35,
                used=2**33 if self.busy else 0,
            )
            for i in range(2)
        ]

    def call(self, route, body=None):
        if route == "config":
            return {"config": self.cfg}
        if route == "library":
            return {"reports": [], "runs": []}
        if route == "run/status":
            return dict(
                running=False, exit_code=0, run_dir="other" if self.swap else self.run
            )
        if route in ("validate", "check-resources", "check-ports"):
            return {"valid": True}
        if route == "run":
            self.calls.append(body)
            self.run = "/runs/2026_" + body["run_name"]
            return dict(run_dir=self.run, running=True)
        if route == "library/scaling":
            self.summary = body
            rows = {}
            for t in body["runs"]:
                tp = int(t["run"].split("_t")[-1].split("_")[0])
                row = rows.setdefault(
                    tp, dict(tp=tp, per_gpu=90, ttft_p95_s=1, blocked=[], runs=[])
                )
                row["runs"].append(dict(id=t["run"], repeat=t["repeat"]))
            if len(body["runs"]) == 1:
                self.frozen_at = len(self.calls)
            return {"groups": [{"configurations": list(rows.values())}]}
        raise AssertionError(route)


class DeskTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.desk = studio.Coordinator(self.folder)
        self.node = FakeNode()
        self.desk.connect("test", self.node)
        self.p = dict(
            tp=[2, 1],
            cards=["g0", "g1"],
            model="test",
            rounds=2,
            goal={"attainment": 0.95, "ttft_s": 1, "tpot_ms": 25},
            input=256,
            output=64,
            concurrency=4,
            requests=8,
        )

    def preview(self, **kw):
        return self.desk.preview("test", {**self.p, **kw})

    def test_rotate_and_archive(self):
        p = self.preview()
        self.assertFalse(self.node.calls)
        with patch("windows.studio.threading.Thread") as thread:
            self.desk.start("test", p["id"])
            thread.return_value.start.assert_called_once()
            with self.assertRaises(studio.Problem):
                self.desk.start("test", p["id"])
        self.desk.execute(p, self.node, self.node.cfg, 0)
        self.assertEqual(
            [len(c["container_cfg"]["devices"]) for c in self.node.calls], [1, 2, 2, 1]
        )
        self.assertEqual(p["status"], "完成")
        self.assertEqual(
            [r["repeat"] for r in self.node.summary["runs"]], ["1", "1", "2", "2"]
        )
        self.assertFalse(any(c["profiler_cfg"]["enable"] for c in self.node.calls))
        self.assertTrue(self.node.cfg["profiler_cfg"]["enable"])
        for f in self.folder.glob("*.json"):
            self.assertNotIn("do-not-persist", f.read_text(encoding="utf8"))
        self.assertEqual(
            studio.Coordinator(self.folder).report(p["id"])["goal"], self.p["goal"]
        )

    def test_guard(self):
        for change in [
            dict(cards=["g0", "g0"]),
            dict(tp=[3]),
            dict(tp=[1, 1]),
            dict(rounds=1),
            dict(model="other"),
            dict(requests=1),
            dict(goal=dict(attainment=2, ttft_s=1, tpot_ms=1)),
        ]:
            with self.assertRaises(studio.Problem):
                self.preview(**change)
        p = self.preview()
        self.desk.connect("test", FakeNode())
        with self.assertRaises(studio.Problem):
            self.desk.start("test", p["id"])
        self.assertFalse(self.node.calls)

    def test_busy_after_confirmation(self):
        p = self.preview()
        self.node.busy = True
        self.desk.execute(p, self.node, self.node.cfg, 0)
        self.assertEqual(p["status"], "已暂停")
        self.assertFalse(self.node.calls)

    def test_changed_run_stops_dispatch(self):
        self.node.swap = True
        p = self.preview()
        self.desk.execute(p, self.node, self.node.cfg, 0)
        self.assertEqual(len(self.node.calls), 1)
        self.assertEqual(p["status"], "已暂停")

    def test_cancel_before_run(self):
        p = self.preview()
        self.desk.cancel.set()
        self.desk.execute(p, self.node, self.node.cfg, 0)
        self.assertEqual(p["status"], "已停排")
        self.assertFalse(self.node.calls)

    def test_restart_does_not_replay(self):
        p = self.preview()
        p["status"] = "执行中"
        studio.save(self.folder / (p["id"] + ".json"), p)
        desk = studio.Coordinator(self.folder)
        self.assertEqual(desk.history()[0]["status"], "已中断")
        self.assertFalse(desk.active)

    def test_freeze_before_candidate_and_match_archive(self):
        p = self.preview(scenario={"fixed": 20, "serial": 40})
        self.desk.execute(p, self.node, self.node.cfg, 0)
        self.assertEqual(p["status"], "完成")
        self.assertEqual(self.node.frozen_at, 1)
        ref = p["reference"]
        self.assertEqual(ref["run"], p["tasks"][0]["run"])
        self.assertAlmostEqual(ref["points"][1]["y"], 75)
        self.assertAlmostEqual(ref["points"][1]["x"], 0.7)

    def test_cancel_during_run(self):
        p = self.preview()
        call = self.node.call

        def fake(route, body=None):
            if route == "run":
                self.desk.cancel.set()
            return call(route, body)

        self.node.call = fake
        self.desk.execute(p, self.node, self.node.cfg, 0)
        self.assertEqual(len(self.node.calls), 1)
        self.assertEqual(p["status"], "已停排")
        self.assertEqual(p["tasks"][0]["status"], "完成")
