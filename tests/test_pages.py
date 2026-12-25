import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vap.agent import llm
from vap.runtime_paths import ASSET_DIR


class PageTests(unittest.TestCase):
    def test_every_page_has_the_same_navigation(self):
        pages = [
            p for p in (ASSET_DIR / "public").glob("*.html") if p.name != "login.html"
        ]
        self.assertGreaterEqual(len(pages), 5)
        for page in pages:
            header = re.search(
                r'<header class="vapBar">.*?</header>', page.read_text("utf-8"), re.S
            )
            self.assertIn(
                '<script src="/public/nav.js"></script>', header[0], page.name
            )
            self.assertNotIn('class="nav', header[0], page.name)
        # The log bar at the bottom is on every page and needs no entry.
        self.assertNotIn(
            "#console", (ASSET_DIR / "public" / "nav.js").read_text("utf-8")
        )


class Refused(Exception):
    status_code = 400


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(llm._WITH_TOOLS, clear=True))
        self.calls = []

    def ask(self, refuse, **options):
        def create(**kwargs):
            self.calls.append(kwargs.get("reasoning_effort"))
            if refuse(kwargs):
                raise Refused("Function tools with reasoning_effort are not supported")
            return "reply"

        chat = SimpleNamespace(completions=SimpleNamespace(create=create))
        client = SimpleNamespace(chat=chat)
        return llm.chat_completion(
            client, messages=[], max_completion_tokens=1, **options
        )

    def test_a_model_that_refuses_tools_while_reasoning_is_asked_again(self):
        refuse = (
            lambda kwargs: "tools" in kwargs and "reasoning_effort" not in kwargs
        )  # noqa: E731
        self.assertEqual(self.ask(refuse, tools=[{}]), "reply")
        self.assertEqual(self.ask(refuse, tools=[{}]), "reply")
        self.assertEqual(self.ask(refuse), "reply")
        self.assertEqual(self.calls, [None, "none", "none", None])

    def test_other_refusals_are_passed_on(self):
        with self.assertRaises(Refused):
            self.ask(lambda kwargs: True)
        with self.assertRaises(Refused):
            self.ask(lambda kwargs: True, tools=[{}])
        self.assertEqual(self.calls, [None, None, "none"])
        self.assertEqual(llm._WITH_TOOLS, {})


if __name__ == "__main__":
    unittest.main()
