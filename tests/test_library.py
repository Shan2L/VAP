import gzip
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from vap.server import events, library, settings, trace_import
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

    def test_trace_for_perfetto(self):
        run = self.upload(self.data)["run"]
        d = library.layers(dict(run_dir=run, workspace=True))
        self.assertEqual(d["merged_traces"], {"b": False})
        version = d["trace_versions"]["b"]
        one = events.trace_file(dict(run=run, file_index=0, version=version))
        self.assertEqual(one.read_bytes(), self.data)
        with self.assertRaises(ValueError):
            events.trace_file(dict(run=run))
        with self.assertRaises(ValueError):
            events.trace_file(dict(run=run, file_index=1, version=version))
        with self.assertRaises(ValueError):
            events.trace_file(dict(run="../" + run))
        merged = one.parent / "x-merged_trace.json.gz"
        merged.write_bytes(gzip.compress(self.data))
        self.assertEqual(events.trace_file(dict(run=run)).name, merged.name)

    def test_workspace_metadata_does_not_change_the_agent_contract(self):
        self.upload(self.data)
        (row,) = list_profile_runs({}, workspace=True)["runs"]
        self.assertFalse(row["timed"])
        self.assertFalse(row["compare"])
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
        self.assertFalse(list_profile_runs({})["runs"])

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
