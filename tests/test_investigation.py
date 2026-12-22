"""Cross-rank investigation provenance, geometry and interval accounting."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vap.agent.tools import register_vap_agent_tools
from vap.analysis import attribution as ta
from vap.analysis import diagnostics
from vap.server import analysis, events, investigation


def span(name, start, dur, stream=1, kind="kernel", **args):
    return dict(
        name=name, ph="X", cat=kind, ts=start, dur=dur, args=dict(stream=stream, **args)
    )


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(self.close)
        logs = Path(tmp.name)
        self.enterContext(patch.object(analysis.settings, "LOGS_DIR", logs))
        self.profile = logs / "run" / "vllm-profile"
        self.profile.mkdir(parents=True)
        self.cache = self.profile.parent / "attribution" / "attribution.json"
        self.cache.parent.mkdir()
        self.records = []
        for i in (0, 1):
            self.records.append(
                [
                    span(
                        "hipLaunchKernel" if i else "hipGraphLaunch",
                        0,
                        1,
                        kind="hip_runtime",
                        correlation=2,
                        grid=[8, 1, 1],
                        block=[64, 1, 1],
                        secret="private",
                    ),
                    span("before", 5, 3),
                    span("add", 10, 10 if i else 2, correlation=2),
                    span("all_reduce", 21, 15),
                    span("add", 50, 2),
                    span("other", 8, 2, stream=2),
                    span("other", 12, 5, stream=2),
                    span("other", 15, 3, stream=3),
                    span("other", 19, 5, stream=2),
                    span("other", 52, 3, stream=3),
                ]
            )
        self.signal = dict(
            source=dict(rank=1, event_id=2, name="add"),
            kind="predecessor",
            step=1,
            hits=1,
            metric_us=8,
            details=dict(
                predecessors=[[0, 2, 2], [1, 2, 10]],
                events=[[0, 3, 15], [1, 3, 15]],
                dim="tp",
                op="all_reduce",
                ordinal=1,
                inferred=True,
            ),
        )
        self.save()

    def close(self):
        with events._LOCK:
            while events._CACHE:
                events._CACHE.popitem()[1].close()

    def save(self):
        for i, rows in enumerate(self.records):
            (
                self.profile / f"dp0_pp0_tp{i}_dcp0_ep0_rank{i}.1700.pt.trace.json"
            ).write_text(json.dumps(dict(traceEvents=rows)))
        files, timeline = ta.select_trace_files(self.profile)
        sig = analysis.trace_signature(files)
        self.args = dict(
            run_dir="run",
            phase="decode",
            rank=1,
            event_id=2,
            version=analysis.trace_version(sig),
        )
        phase = dict(
            diagnostics=dict(steps=1, items=[], additional=[self.signal]),
            token_timeline=dict(
                ranks=[
                    dict(
                        rank=i,
                        file_index=files.index(
                            next(f for f in files if f"rank{i}." in f.name)
                        ),
                    )
                    for i in range(2)
                ]
            ),
        )
        self.cache.write_text(
            json.dumps(
                dict(
                    phases=dict(decode=phase),
                    meta=dict(trace_signature=sig, timeline=timeline, run_dir="run"),
                    schema_version=ta.SCHEMA_VERSION,
                )
            )
        )

    def query(self, **changes):
        return investigation.investigate_kernel(self.args | changes)

    def test_representative_kernel_not_screened(self):
        data = json.loads(self.cache.read_text())
        edges = [
            dict(
                rank=r,
                src=0,
                dst=1,
                comm=3,
                events=[[1, 0, "other", 3, 0], [2, 1, "other", 2, 0]],
            )
            for r in range(2)
        ]
        step = data["phases"]["decode"]["token_timeline"]
        step.update(
            sample_index=2,
            median_of=6,
            critical=dict(
                names=["before", "add"],
                nodes=[{}, dict(incoming=[0, 1], ordinal=1, op="all_reduce")],
                edges=edges,
            ),
        )
        self.cache.write_text(json.dumps(data))
        x = self.query(scope="representative", event_id=1)
        self.assertEqual([r["event_id"] for r in x["members"]], [1, 1])
        self.assertEqual(x["step"], 3)
        self.assertIsNone(x["hits"])
        self.assertFalse(x["members"][0]["immediate"])
        with self.assertRaises(ValueError):
            self.query(scope="representative", event_id=4)
        edges[0]["events"].append([4, 0, "other", 2, 0])
        self.cache.write_text(json.dumps(data))
        self.assertEqual(
            len(self.query(scope="representative", event_id=1)["members"]), 1
        )

    def test_shared_boundaries_and_overlap_union(self):
        result = self.query()
        a, b = result["members"]
        self.assertEqual((a["overlap_us"], a["overlapping"]), (0, 0))
        self.assertEqual((b["overlap_us"], b["overlapping"]), (7, 1))
        self.assertEqual(b["previous"]["gap_us"], 2)
        self.assertEqual(b["following"]["gap_us"], 1)
        self.assertTrue(b["immediate"])
        self.assertEqual(result["peak_ratio"], 5)
        self.assertEqual(result["median_ratio"], 3)
        self.assertIsNone(result["root_cause"])

    def test_missing_graph_geometry_and_gpu_priority(self):
        r = self.query()
        self.assertEqual(r["members"][0]["geometry"], {})
        self.assertEqual(r["geometry"]["grid"], "partial")
        self.assertNotIn("private", json.dumps(r))
        self.records[0][2]["args"].update(grid=[8, 1, 1], block=[64, 1, 1])
        self.records[1][2]["args"].update(grid=[3, 1, 1], block="untrusted")
        self.save()
        r = self.query()
        self.assertEqual(
            r["geometry"],
            {"grid": "different", "block": "equal", "shared memory": "missing"},
        )
        self.assertEqual(
            r["members"][1]["geometry_source"], {"grid": "gpu", "block": "launch"}
        )

    def test_launch_fanout_and_ambiguous_correlation(self):
        self.records[1].append(span("child", 80, 1, correlation=2))
        self.save()
        b = self.query()["members"][1]
        self.assertEqual(b["fanout"], 2)
        self.assertFalse(b["geometry"])
        self.records[1].append(self.records[1][0])
        self.save()
        self.assertEqual(self.query()["members"][1]["launch_match"], "ambiguous")

    def test_unknown_stream_multiple_devices_and_nonadjacent_comm(self):
        self.records[0][5]["args"].pop("stream")
        self.records[1][5]["args"]["device"] = 2
        self.save()
        a, b = self.query()["members"]
        self.assertIsNone(a["overlapping"])
        self.assertIsNone(b["overlap_us"])
        self.assertFalse(b["immediate"])
        self.records[0].append(span("extra", 15, 2))
        self.save()
        self.assertFalse(self.query()["members"][0]["immediate"])

    def test_long_name_collisions(self):
        prefix = "a" * 256
        self.signal["source"]["name"] = prefix
        for records in self.records:
            records[2]["name"] = prefix + "x"
        self.save()
        self.assertEqual(self.query()["name"], prefix + "x")
        self.records[1][2]["name"] = prefix + "y"
        self.save()
        with self.assertRaisesRegex(ValueError, "kernel name"):
            self.query()

    def test_reject_stale_or_unmatched_sources(self):
        for changes in (
            dict(rank=True),
            dict(rank=0),
            dict(event_id=1),
            dict(phase="other"),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.query(**changes)
        with self.assertRaisesRegex(RuntimeError, "Trace changed"):
            self.query(version="old")
        next(self.profile.glob("*.json")).write_text("{}")
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.query(version=None)
        self.cache.unlink()
        with self.assertRaisesRegex(ValueError, "compare_runs"):
            self.query()

    def test_overlap_sweep_matches_brute_force(self):
        rng = random.Random(717)
        spans = [
            (rng.randrange(400), rng.randrange(1, 8), rng.randrange(7))
            for _ in range(200)
        ]
        self.records[1].extend(
            span("add" if i % 2 else "aux", *row) for i, row in enumerate(spans)
        )
        self.save()
        gpu = [
            (x["ts"], x["dur"], x["args"]["stream"], x["name"])
            for x in self.records[1]
            if x["cat"] == "kernel"
        ]
        count = sum(
            any(s != t and x < y + dy and y < x + dx for y, dy, t, _ in gpu)
            for x, dx, s, n in gpu
            if n == "add"
        )
        self.assertEqual(self.query()["members"][1]["overlapping"], count)

    def test_registered_tool_and_shortlist(self):
        tools = {}

        class Registry:
            def register_tool(self, tool):
                tools[tool.name] = tool

        register_vap_agent_tools(Registry())
        tool = tools["investigate_kernel"]
        self.assertEqual(tool.safety, "read_only")
        args = self.args.copy()
        args.pop("version")
        self.assertEqual(tool.handler(args), self.query())
        rows = [
            self.signal | dict(kind=k)
            for k in ("wait", "wait", "compute", "exposed", "predecessor")
        ]
        self.assertIn(
            "same-stream predecessor",
            " ".join(diagnostics.shortlist(dict(items=rows, steps=1))),
        )
