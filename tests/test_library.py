import gzip
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from vap.server import library, settings, trace_import
from vap.server.analysis import list_profile_runs


class LibraryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.logs = Path(self.tmp.name) / "logs"
        self.logs.mkdir()
        self.enterContext(patch.object(settings, "LOGS_DIR", self.logs))
        self.data = json.dumps(
            {
                "traceEvents": [
                    {
                        "name": "gemm",
                        "ph": "X",
                        "cat": "kernel",
                        "ts": 20,
                        "dur": 10,
                        "args": {"stream": 1},
                    }
                ]
            }
        ).encode()

    def upload(self, body, name="rank0.json"):
        return trace_import.upload(
            io.BytesIO(body), len(body), logs=self.logs, name=name
        )

    def test_raw(self):
        result = self.upload(self.data)
        self.assertFalse(result["annotated"])
        r = self.logs / result["run"]
        self.assertEqual(list_profile_runs({})["runs"][0]["rank_traces"], 1)
        d = library.layers(dict(run_dir=r.name, workspace=True))
        self.assertEqual(d["event_count"], 1)
        self.assertTrue(d["source_only"])
        self.assertEqual(
            d["comparison"]["phases"]["source"]["timeline"]["b"]["window_us"], 10
        )
        self.assertFalse(list_profile_runs({}, workspace=True)["runs"][0]["compare"])
        with self.assertRaises(ValueError):
            library.from_measurements(
                dict(hardware="gpu", runs=[dict(run=r.name, repeat="p1")])
            )

    def test_catalog_includes_workspace_metadata_without_changing_the_agent_contract(
        self,
    ):
        self.upload(self.data)
        catalog = library.catalog()
        self.assertEqual(len(catalog["runs"]), 1)
        self.assertFalse(catalog["runs"][0]["timed"])
        self.assertFalse(catalog["runs"][0]["compare"])
        self.assertNotIn("timed", list_profile_runs({})["runs"][0])

    def test_transport_independent_import_and_short_body_cleanup(self):
        other = Path(self.tmp.name) / "other"
        with self.assertRaises(ValueError):
            trace_import.upload(
                io.BytesIO(self.data), len(self.data) + 1, logs=other, name="trace.json"
            )
        self.assertFalse(list(other.iterdir()))
        result = trace_import.upload(
            io.BytesIO(self.data), len(self.data), logs=other, name="trace.json"
        )
        self.assertTrue((other / result["run"]).is_dir())
        self.assertFalse(library.catalog()["runs"])

    def test_zip(self):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr("../rank0.pt.trace.json", self.data)
            z.writestr("sub/rank1.pt.trace.json.gz", gzip.compress(self.data))
            z.writestr("config.json", "{}")
        r = self.upload(b.getvalue(), "test.zip")
        self.assertEqual(r["ranks"], 2)
        self.assertFalse((self.logs / r["run"] / "config.json").exists())
        self.assertFalse((self.logs / "rank0.pt.trace.json").exists())

    def test_reject_bad_upload(self):
        with self.assertRaises(ValueError):
            self.upload(b'{"traceEvents":[]}')
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for part in ("a", "b"):
                z.writestr(part + "/rank0.pt.trace.json", self.data)
        with self.assertRaises(ValueError):
            self.upload(b.getvalue(), "test.zip")
        self.assertFalse(list(self.logs.iterdir()))

    def test_saved_report(self):
        reports = self.logs.parent / "reports"
        reports.mkdir()
        (reports / "one.json").write_text('{"schema_version":1}')
        self.assertEqual(library.read_report("one.json")["schema_version"], 1)
        with self.assertRaises(ValueError):
            library.read_report("../reports/one.json")

    def test_local_pairing_requires_approval_and_nonce(self):
        from vap.server import pairing

        ticket = pairing.step("begin", {})
        self.assertFalse(pairing.step("finish", ticket)["ready"])
        pairing.step("approve", {"code": ticket["code"]})
        with self.assertRaises(ValueError):
            pairing.step("finish", dict(ticket, nonce="wrong"))
        self.assertTrue(pairing.step("finish", ticket)["ready"])
        with self.assertRaises(ValueError):
            pairing.step("finish", ticket)

    def test_local_pairing_expires(self):
        from vap.server import pairing

        with patch.object(pairing.time, "monotonic", return_value=100):
            ticket = pairing.step("begin", {})
        with patch.object(pairing.time, "monotonic", return_value=221):
            with self.assertRaises(ValueError):
                pairing.step("approve", ticket)
