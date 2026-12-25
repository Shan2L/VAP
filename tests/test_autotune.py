"""Autotune snapshots are optional, per-run build evidence."""

import base64
import hashlib
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vap.analysis import autotune as at
from vap.analysis import tuning_evidence as evidence
from vap.analysis.trace_identity import trace_signature
from vap.pipelines.services import tuning

KERNEL = "triton_poi_fused_add_2"


class TuningTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.build = self.root / "torch_compile_cache" / "torch_aot_compile" / "demo"
        self.configs = self.build / "inductor_cache" / "ab"
        self.configs.mkdir(parents=True)
        self.profile = self.root / "vllm-profile"
        self.profile.mkdir()
        self.trace = self.profile / "dp0_pp0_tp0_dcp0_ep0_rank0.1700.pt.trace.json"
        self.trace.write_text("{}")
        self.worker(0, 1024)
        self.worker(1, 2048, reverse=True)

    def worker(self, rank, block, reverse=False, dp=0):
        path = self.build / f"rank_{rank}_{dp}" / "model"
        path.parent.mkdir(exist_ok=True)
        code = b"\x7fELF" + str(block).encode()
        digest = hashlib.sha256(code)
        key = base64.b32encode(digest.digest()).decode().rstrip("=")
        meta = json.dumps(
            dict(
                name=KERNEL,
                hash=digest.hexdigest(),
                num_warps=4,
                extern_libs="not retained",
            )
        ).encode()
        files = [
            (KERNEL + ".json", meta),
            ("__grp__" + KERNEL + ".json", b"{}"),
            (KERNEL + ".hsaco", code),
        ]
        if reverse:
            files.reverse()
        archive = pickle.dumps({key: files}, protocol=5)
        path.write_bytes(pickle.dumps({"compiled": archive}, protocol=5))
        best = self.configs / f"{rank}_{dp}.best_config"
        best.write_text(
            json.dumps(
                dict(
                    triton_cache_hash=key,
                    XBLOCK=block,
                    num_warps=4,
                    secret="not retained",
                )
            )
        )
        return path, best

    def test_compares_fresh_workers_by_embedded_hash(self):
        with patch.dict("os.environ", VLLM_CACHE_ROOT=str(self.root)):
            rows = at.discover(0)
            self.assertEqual(at.discover(10**25), [])
        self.assertNotIn("not retained", json.dumps(rows))
        r = at.summarize(rows)
        self.assertEqual(r["checked"], 1)
        finding = r["findings"][0]
        self.assertEqual(finding["changed"], ["XBLOCK"])
        self.assertEqual(
            [m["params"]["XBLOCK"] for m in finding["members"]], [1024, 2048]
        )

    def test_multiple_choices_on_same_rank_are_never_guessed(self):
        rows = at.inventory(self.build)
        rows[0]["kernels"][KERNEL].append(rows[1]["kernels"][KERNEL][0])
        r = at.compare(rows, KERNEL, [0, 1])
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["members"][0]["source"], "ambiguous")
        self.assertEqual(at.compare(rows + rows, KERNEL, [0, 1])["matched"], 0)

    def test_hash_conflict_and_missing_config(self):
        _, best = self.worker(2, 1024)
        best.write_text(json.dumps(json.loads(best.read_text()) | {"XBLOCK": 512}))
        (self.configs / "1_0.best_config").unlink()
        r = at.compare(at.inventory(self.build), KERNEL, [0, 1, 2])
        self.assertEqual(
            [m["source"] for m in r["members"]],
            ["conflict", "metadata_only", "conflict"],
        )
        self.assertEqual(r["status"], "incomplete")

    def test_identical_settings_do_not_prove_identical_binary(self):
        self.worker(1, 1024)
        rows = at.inventory(self.build)
        self.assertEqual(at.compare(rows, KERNEL, [0, 1])["status"], "consistent")
        rows[0]["kernels"][KERNEL][0]["sha256"] = "b" * 64
        self.assertEqual(at.compare(rows, KERNEL, [0, 1])["status"], "binary_only")

    def test_dp_isolation(self):
        self.worker(0, 2048, dp=1)
        self.worker(1, 2048, dp=1)
        rows = at.inventory(self.build)
        r = at.summarize(rows)
        self.assertEqual(r["checked"], 2)
        self.assertEqual([f["dp"] for f in r["findings"]], [0])
        evidence.persist(self.profile, rows)
        result = evidence.kernel_report(
            self.root, trace_signature([self.trace]), KERNEL, [0, 1], {"dp": 2}
        )
        self.assertEqual(result["status"], "replica_unresolved")

    def test_no_execution_or_following_model_symlinks(self):
        sentinel = self.root / "sentinel"

        class Trap:
            def __reduce__(self):
                return Path.touch, (sentinel,)

        path, _ = self.worker(0, 1024)
        path.write_bytes(pickle.dumps(Trap()))
        dest = self.root / "outside"
        path1, _ = self.worker(1, 2048)
        path1.rename(dest)
        try:
            path1.symlink_to(dest)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege unavailable")
            raise
        rows = at.inventory(self.build)
        self.assertFalse(sentinel.exists())
        self.assertEqual(rows, [dict(dp=0, rank=0, kernels={})])

    def test_manifest_stale_invalid_and_symlink(self):
        sig = trace_signature([self.trace])
        self.assertIsNone(evidence.summary(self.root, sig))
        evidence.persist(self.profile, at.inventory(self.build))
        name = KERNEL + ".kd"
        self.assertEqual(
            evidence.kernel_report(self.root, sig, name, [0, 1], {})["status"],
            "different",
        )
        self.assertEqual(evidence.summary(self.root, sig)["count"], 1)
        self.trace.write_text("changed")
        self.assertIsNone(evidence.summary(self.root, trace_signature([self.trace])))
        snap = self.root / evidence.FILE
        other = self.root / "linktarget"
        snap.rename(other)
        try:
            snap.symlink_to(other)
            self.assertFalse(evidence.read(self.root, sig))
            snap.unlink()
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
        snap.write_text("{")
        self.assertFalse(evidence.read(self.root, sig))

    def test_failed_container_probe_does_not_break_profile(self):
        runner = Mock()
        runner.process.run.side_effect = RuntimeError("timeout")
        self.assertEqual(tuning.mark([runner]), [])
        self.assertEqual(tuning.collect([(runner, "123")]), [])
        tuning.save(self.profile, [dict(kernel="unexpected")])
        self.assertFalse((self.root / evidence.FILE).exists())

    def test_pipeline_capture_and_scope(self):
        runner = Mock()
        rows = at.inventory(self.build)
        runner.process.run.side_effect = [
            Mock(exit_code=0, stdout=b"100", stdout_text="100"),
            Mock(exit_code=0, stdout=b"[]", stdout_text=json.dumps(rows)),
        ]
        tuning.save(self.profile, tuning.collect(tuning.mark([runner])))
        self.assertEqual(evidence.read(self.root, trace_signature([self.trace])), rows)
        self.assertEqual(
            runner.process.run.call_args.args[0][-2:], ["--collect-since", "100"]
        )
