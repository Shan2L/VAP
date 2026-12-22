import tempfile
import unittest
from pathlib import Path

from vap.analysis.kernel_variants import inspect_variants


class KernelVariantTests(unittest.TestCase):
    def test_cache_is_not_execution_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            a, b = b"\x7fELF\x00a", b"\x7fELF\x00b"
            for i, content in enumerate([a, a, b]):
                path = cache / str(i) / "add.hsaco"
                path.parent.mkdir()
                path.write_bytes(content)
            paths = []
            for i, content in enumerate([b"add.kd", a + b"extra" + a, b + a]):
                file = cache / str(i) / "model"
                file.write_bytes(content)
                paths.append(file)
            result = inspect_variants(cache, "add.kd", paths)
            self.assertEqual(result["compiled_objects"], 2)
            self.assertEqual(
                [w["status"] for w in result["workers"]],
                ["missing", "unique", "ambiguous"],
            )
            with self.assertRaises(ValueError):
                inspect_variants(cache, "../add", paths)
            with self.assertRaises(ValueError):
                inspect_variants(cache, "missing", paths)
