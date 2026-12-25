import tempfile
import unittest
from pathlib import Path

from vap.remote import rules

FILE = "v1/core/sched/scheduler.py"
SOURCE = """
class Scheduler:
    def schedule(self):
        return {limit}
"""


class RuleTests(unittest.TestCase):
    def read(self, source: str) -> str | None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, FILE)
            path.parent.mkdir(parents=True)
            path.write_text(source, encoding="utf-8")
            return rules.fingerprints(root)["Scheduler.schedule"]

    def test_only_code_counts(self) -> None:
        plain = self.read(SOURCE.format(limit=1))
        noted = SOURCE.format(limit="1  # note").replace(
            "self):", 'self):\n        "Text"'
        )
        self.assertNotEqual(plain, self.read(SOURCE.format(limit=2)))
        self.assertEqual(plain, self.read(SOURCE.format(limit="1  # note")))
        self.assertEqual(self.read(noted), self.read(noted.replace("Text", "Other")))
        self.assertIsNone(self.read("class Scheduler: pass"))

    def test_every_function_has_a_known_version(self) -> None:
        names = {
            n for files in rules.SOURCES.values() for row in files.values() for n in row
        }
        self.assertEqual(names, set(rules.KNOWN))

    def test_the_rules_of_unread_functions_are_reported(self) -> None:
        found = {name: known[-1] for name, known in rules.KNOWN.items()}
        self.assertEqual(rules.changed(found, list(rules.SOURCES)), [])
        found["Scheduler.schedule"] = None
        self.assertEqual(rules.changed(found, list(rules.SOURCES)), ["pp"])
        self.assertEqual(rules.changed(found, ["tp"]), [])
        self.assertIsNone(rules.changed(None, ["tp"]))


if __name__ == "__main__":
    unittest.main()
