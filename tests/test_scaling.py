from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from vap import cli
from vap.analysis.attribution import CATEGORIES
from vap.analysis.scaling import Goal, analyze, sources
from vap.analysis.scaling.inputs import TIMED
from vap.analysis.scaling.report import render


class ScalingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "sweep.json"
        self.rows = []
        self.goal = Goal(2, 150, 0.75)
        for tp in (1, 2, 4):
            for repeat in (1, 2):
                self.make(tp, repeat)

    def put(self, path, obj):
        (self.root / path).write_text(json.dumps(obj), encoding="utf-8")

    def edit(self, path, **updates):
        data = json.loads((self.root / path).read_text())
        self.put(path, {**data, **updates})

    def make(self, tp, repeat):
        name = f"m_p{repeat}_tp{tp}_c4"
        d = self.root / name
        d.mkdir()
        self.rows.append(dict(id=name, dir=name, repeat=repeat))
        self.put(
            d / "config.json",
            dict(
                model_cfg={"model_name": "toy"},
                container_cfg=dict(
                    image_name="image",
                    image_tag="v1",
                    env_vars={"secret": "never-display"},
                ),
                vllm_deploy_cfg={"-tp": tp},
                vllm_bench_cfg={
                    "--dataset-name": "random",
                    "--max-concurrency": 4,
                    "--random-input-len": 32,
                    "--random-output-len": 3,
                    "--num-prompts": 4,
                },
            ),
        )
        ts = [1, 2, 3, 4] if tp == 1 else [1, 1, 1, 3]
        duration = {1: 12, 2: 5, 4: 4}[tp]
        self.put(
            d / "vllm_bench.json",
            dict(
                date=f"20260101-00000{repeat}",
                completed=4,
                num_prompts=4,
                failed=0,
                max_concurrency=4,
                input_lens=[32] * 4,
                output_lens=[3] * 4,
                total_output_tokens=12,
                duration=duration,
                output_throughput=12 / duration,
                ttfts=ts,
                latencies=[t + 0.2 for t in ts],
            ),
        )
        (d / "vap_log.txt").write_text(TIMED)
        (d / "vllm_deploy.log").write_text(
            "GPU KV cache size: 12,000 tokens\n12-31 23:59:59 Running: 3 reqs, Waiting: 1 reqs, GPU KV cache usage: 90.0%\n01-01 01:00:00 Running: 3 reqs, Waiting: 1 reqs, GPU KV cache usage: 98.0%\n"
        )

    def inputs(self):
        self.put(
            self.manifest, dict(schema_version=1, hardware="toy-x", runs=self.rows)
        )
        return sources(self.manifest, None, None)

    def group(self):
        return analyze(self.inputs(), self.goal)["groups"][0]

    def test_latency_export_is_optional_and_preserves_joint_measurements(self):
        def first_run(payload):
            return payload["groups"][0]["configurations"][0]["runs"][0]

        self.assertNotIn(
            "latency_pairs_s_ms", first_run(analyze(self.inputs(), self.goal))
        )
        result = analyze(self.inputs(), None, include_latencies=True)
        for cfg in result["groups"][0]["configurations"]:
            for run in cfg["runs"]:
                self.assertEqual(run["role"], "timed")
                pairs = run["latency_pairs_s_ms"]
                self.assertEqual(len(pairs), 4)
                self.assertAlmostEqual(pairs[0][1], 100)
                self.assertNotIn("attainment", run)
        self.assertNotIn("never-display", json.dumps(result))

    def test_selection_and_frontier(self):
        g = self.group()
        self.assertEqual(g["min_tp"], 2)
        a, b, c = g["configurations"]
        self.assertEqual([r["frontier"] for r in (a, b, c)], [False, True, False])
        self.assertAlmostEqual(b["efficiency"], 1.2)
        self.assertAlmostEqual(b["goodput_per_gpu"], 0.3)
        self.assertAlmostEqual(b["ttft_p95_s"], 2.7)
        self.assertEqual((a["samples"], a["pressure"]), (2, 2))
        self.assertEqual(a["runs"][0]["kv_tokens"], 12000)
        self.assertIn("linear", g["comparisons"][0]["findings"][0])

    def test_each_repeat_must_meet_goal_jointly(self):
        # Three requests pass each limit separately but only two pass both.
        self.edit("m_p2_tp2_c4/vllm_bench.json", latencies=[1.2, 1.2, 1.8, 3.2])
        g = self.group()
        self.assertEqual(g["configurations"][1]["runs"][1]["hits"], 2)
        self.assertEqual(g["min_tp"], 4)

    def test_descriptive_and_unmet(self):
        d = analyze(self.inputs(), None)
        self.assertEqual(d["groups"][0]["status"], "descriptive")
        self.assertIsNone(d["groups"][0]["min_tp"])
        self.assertEqual(
            analyze(self.inputs(), Goal(0.01, 100, 1))["groups"][0]["status"], "unmet"
        )

    def test_two_or_more_repeats(self):
        self.make(1, 3)
        self.assertIsNone(self.group()["min_tp"])
        self.make(2, 3)
        self.assertEqual(self.group()["min_tp"], 2)

    def test_failed_or_incomplete_repeats(self):
        self.edit("m_p2_tp2_c4/vllm_bench.json", failed=1)
        self.assertEqual(self.group()["min_tp"], 4)
        self.rows.pop()
        self.assertIsNone(self.group()["min_tp"])

    def test_duplicate_ids_and_measurements(self):
        self.rows[0]["id"] = self.rows[1]["id"]
        with self.assertRaises(ValueError):
            self.inputs()
        self.rows[0]["id"] = "other"
        self.rows[3]["dir"] = self.rows[2]["dir"]
        self.assertEqual(self.group()["min_tp"], 4)

    def test_invalid_timing_and_status(self):
        (self.root / "m_p1_tp2_c4/vap_log.txt").write_text(
            "Profiled benchmark finished"
        )
        self.put("m_p2_tp4_c4/run_status.json", dict(status="interrupted"))
        result = analyze(self.inputs(), self.goal)
        self.assertEqual(len(result["issues"]), 2)
        self.assertIsNone(result["groups"][0]["min_tp"])

    def test_unavailable_latency_and_missing_samples(self):
        self.edit("m_p1_tp2_c4/vllm_bench.json", latencies=[])
        (self.root / "m_p1_tp4_c4/vllm_deploy.log").unlink()
        g = self.group()
        self.assertEqual(g["min_tp"], 4)
        self.assertTrue(g["configurations"][2]["runs"][0]["warnings"])

    def test_distinct_hardware_and_revisions(self):
        self.rows[2]["hardware"] = "other"
        self.rows[3]["revision"] = "new"
        d = analyze(self.inputs(), self.goal)
        self.assertEqual(len(d["groups"]), 3)
        self.assertNotIn(2, [g["min_tp"] for g in d["groups"]])

    def test_unsupported_layout(self):
        self.edit("m_p1_tp2_c4/config.json", vllm_deploy_cfg={"-tp": 2, "-pp": 2})
        d = analyze(self.inputs(), self.goal)
        self.assertEqual(len(d["issues"]), 1)
        self.assertEqual(d["groups"][0]["min_tp"], 4)

    def test_reports_do_not_expose_private_config_or_inject_html(self):
        self.rows[0]["id"] = "<script>alert(1)</script>"
        result = analyze(self.inputs(), self.goal)
        html, md = render(result)
        self.assertNotIn("<script>", html)
        self.assertNotIn("never-display", html + md + json.dumps(result))
        self.assertNotIn(str(self.root), html + md + json.dumps(result))

    def test_cli(self):
        self.inputs()
        args = [
            "scaling",
            "analyze",
            "--manifest",
            str(self.manifest),
            "--out",
            str(self.root / "out"),
        ]
        with redirect_stdout(StringIO()), self.assertRaises(SystemExit) as ctx:
            cli.main(
                args
                + [
                    "--ttft-s",
                    "2",
                    "--tpot-ms",
                    "150",
                    "--attainment",
                    "0.75",
                    "--include-latencies",
                ]
            )
        self.assertEqual(ctx.exception.code, 0)
        for name in ("index.html", "summary.md", "scaling.json"):
            self.assertTrue((self.root / "out" / name).is_file())
        self.assertIn(
            "latency_pairs_s_ms",
            (self.root / "out" / "scaling.json").read_text(encoding="utf8"),
        )
        for bad in [
            ["--ttft-s", "1"],
            ["--ttft-s", "nan", "--tpot-ms", "5", "--attainment", "1"],
        ]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ctx:
                cli.main(args + bad)
            self.assertEqual(ctx.exception.code, 2)

    def test_legacy_tsv_relocation_and_postprocessing_exit(self):
        d = self.root / "m_p1_tp1_c4"
        (self.root / "tp_vap_configs").mkdir()
        (self.root / "tp_vap_configs" / (d.name + ".json")).write_bytes(
            (d / "config.json").read_bytes()
        )
        path = self.root / "runs.tsv"
        path.write_text(
            "name\tlog_dir\trc\tseconds\tbench_json\n"
            + f"{d.name}\tlog\t130\t1\t{d.name}/vllm_bench.json\n"
        )
        entries = sources(path, "baseline", self.root)
        self.assertEqual(analyze(entries, None)["timed_runs"], 0)
        (d / "vap_log.txt").write_text(
            TIMED + "\nProfiled benchmark finished\nTensorBoard started\n"
        )
        d = analyze(entries, None)
        self.assertEqual(d["timed_runs"], 1)
        self.assertEqual(d["groups"][0]["status"], "insufficient_data")

    def test_different_active_work_blocks_kernel_comparison(self):
        for tp, active in [(1, 2), (2, 4), (4, 4)]:
            row = self.rows[(tp // 2) * 2]
            row["attribution"] = row["dir"] + "/attr.json"
            values = {k: 0.0 for k in CATEGORIES}
            values.update(attention=8000 / tp, comm_xfer=tp * 100, idle=100)
            self.put(
                row["attribution"],
                dict(
                    meta=dict(
                        model="toy",
                        concurrency=4,
                        topology=dict(tp=tp),
                        workload={"--random-input-len": 32, "--random-output-len": 3},
                    ),
                    quality={},
                    phases=dict(
                        decode=dict(
                            steps=10,
                            sequences_per_step=active,
                            mean={"__step__": values},
                        )
                    ),
                ),
            )
        g = self.group()
        first, last = g["comparisons"]
        self.assertNotIn("decode_delta_ms", first)
        self.assertIn("Unequal active", str(first["findings"]))
        self.assertAlmostEqual(last["decode_delta_ms"]["comm_xfer"], 0.2)
        self.assertAlmostEqual(last["decode_delta_ms"]["attention"], 0)

    def test_one_output_token_keeps_throughput_only(self):
        for row in self.rows:
            path = row["dir"] + "/config.json"
            cfg = json.loads((self.root / path).read_text())
            cfg["vllm_bench_cfg"]["--random-output-len"] = 1
            self.put(path, cfg)
            b = row["dir"] + "/vllm_bench.json"
            self.edit(
                b,
                output_lens=[1] * 4,
                total_output_tokens=4,
                output_throughput=4
                / json.loads((self.root / b).read_text())["duration"],
            )
        self.assertIsNone(self.group()["min_tp"])

    def test_missing_file_is_anonymous_in_report(self):
        (self.root / "m_p1_tp2_c4/vllm_bench.json").unlink()
        result = analyze(self.inputs(), self.goal)
        self.assertEqual(len(result["issues"]), 1)
        self.assertNotIn(str(self.root), json.dumps(result))

    def test_legacy_missing_marker_blocks_truncated_run(self):
        (self.root / "m_p1_tp2_c4/vap_log.txt").write_text(
            "Profiled benchmark finished"
        )
        self.assertEqual(self.group()["min_tp"], 4)

    def test_required_ttft_and_infeasible_tpot(self):
        g = self.group()
        self.assertEqual(g["configurations"][1]["required_ttft_s"], 1)
        d = analyze(self.inputs(), Goal(100, 10, 0.75))
        r = d["groups"][0]["configurations"][1]
        self.assertIsNone(r["required_ttft_s"])
        self.assertFalse(r["passed"])
        self.assertIn("infeasible", render(d)[0])
