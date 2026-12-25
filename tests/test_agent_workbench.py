import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from tests.test_agent_runtime import FakeLLM, text_chunks, tool_chunks
from tests.test_batch import BASE, KNOWN
from vap.agent import tools, workbench
from vap.agent.runtime import PAGE, VAPAgentRuntime
from vap.agent.store import AgentStore
from vap.server import batch, batch_rows


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runtime = VAPAgentRuntime(AgentStore(folder / "agent.sqlite3"))
        tools.register_vap_agent_tools(self.runtime)
        for target in (
            patch.dict("os.environ", {"VAP_LLM_SUBSCRIPTION_KEY": "k"}),
            patch.object(batch, "_folder", return_value=folder / "collections"),
            patch.object(batch, "_wake"),
            patch.object(batch.ssh, "resolve", lambda host: host),
            patch.object(batch_rows, "options", lambda base, fresh=False: KNOWN),
            patch.object(
                batch_rows,
                "rehearse",
                lambda b, rows, k: {"errors": [""] * len(rows), "unsure": ""},
            ),
        ):
            self.enterContext(target)

    def talk(self, *responses, page=None):
        self.llm = FakeLLM(*responses)
        self.enterContext(
            patch.object(self.runtime, "_create_client", return_value=self.llm)
        )
        return self.runtime.chat({"message": "hi", "page": page or {"config": BASE}})

    def test_the_page_reaches_the_model_without_secrets(self):
        self.talk(tool_chunks(("c1", "get_config", "{}")), text_chunks("ok"))
        sent = json.dumps(self.llm.requests)
        self.assertIn("Qwen3-0.6B", sent)
        self.assertNotIn("hf_private", sent)

    def test_secrets_come_back_when_a_config_is_used(self):
        token = PAGE.set({"config": BASE})
        self.addCleanup(PAGE.reset, token)
        config = workbench.hide(BASE)
        self.assertEqual(workbench.chosen_config({"config": config}), BASE)
        config["container_cfg"]["env_vars"]["OTHER_TOKEN"] = workbench.HIDDEN
        with self.assertRaisesRegex(ValueError, "OTHER_TOKEN"):
            workbench.chosen_config({"config": config})

    def test_batch_runs_only_after_approval(self):
        rows = {
            "name": "n",
            "experiments": [{"vllm": {"--max-num-seqs": 8}, "repeat": 2}],
        }
        asked = self.talk(
            tool_chunks(("c1", "run_experiments", json.dumps(rows))),
            text_chunks("started"),
        )
        self.assertEqual(batch.answer({"action": "list"})["items"], [])
        plan = dict(asked["approval"]["plan"])
        self.assertEqual(plan["机器"], "box")
        self.assertIn("--max-num-seqs", plan["第 1 条"])
        self.runtime.approve(asked["approval"]["approval_id"])
        (item,) = batch.answer({"action": "list"})["items"]
        self.assertEqual((item["name"], item["runs"]), ("n", 2))
        found = workbench.collection({"id": item["id"]})
        self.assertEqual(
            found["experiments"][0]["changes"], {"vllm": {"--max-num-seqs": 8}}
        )
        self.assertNotIn("hf_private", json.dumps(found))

    def test_wrong_rows_are_told_and_start_nothing(self):
        rows = {"name": "n", "experiments": [{"vllm": {"--max-num-seqs": -1}}]}
        asked = self.talk(
            tool_chunks(("c1", "run_experiments", json.dumps(rows))),
            text_chunks("wrong"),
        )
        self.assertEqual(asked["type"], "message")
        self.assertIn(
            "必须大于 0", json.dumps(self.llm.requests[-1], ensure_ascii=False)
        )
        self.assertEqual(batch.answer({"action": "list"})["items"], [])

    def test_a_plan_that_changed_is_not_executed(self):
        page = {"config": deepcopy(BASE)}
        asked = self.talk(
            tool_chunks(("c1", "start_run", "{}")), text_chunks("again"), page=page
        )
        self.assertEqual(dict(asked["approval"]["plan"])["机器"], "box")
        page["config"]["host"] = "elsewhere"
        with patch.object(tools, "start_vap_run") as start:
            self.runtime.approve(asked["approval"]["approval_id"])
        start.assert_not_called()

    def test_run_uses_the_config_of_the_page(self):
        asked = self.talk(tool_chunks(("c1", "start_run", "{}")), text_chunks("ok"))
        with (
            patch.object(tools, "start_vap_run", return_value={}) as start,
            patch.object(tools, "save_temp_config") as save,
        ):
            self.runtime.approve(asked["approval"]["approval_id"])
        save.assert_called_once_with(BASE)
        start.assert_called_once()

    def test_changes_the_config_of_the_page(self):
        page = {"page": "环境配置", "config": deepcopy(BASE)}
        edits = {"vllm": {"--max-num-seqs": 8}, "bench": {"--max-concurrency": 4}}
        found = self.talk(
            tool_chunks(("c1", "change_config", json.dumps(edits))),
            text_chunks("ok"),
            page=page,
        )
        (event,) = found["tool_events"]
        config = event["page_config"]
        self.assertEqual(config["vllm_deploy_cfg"]["--max-num-seqs"], 8)
        self.assertEqual(config["container_cfg"], BASE["container_cfg"])
        sent = json.dumps(self.llm.requests, ensure_ascii=False)
        self.assertIn("8 → 4", sent)
        self.assertNotIn("hf_private", sent)

    def test_config_is_changed_only_on_its_page_and_only_if_valid(self):
        for page, edits in (
            ({"page": "批量实验", "config": BASE}, {"bench": {"--max-concurrency": 4}}),
            (
                {"page": "环境配置", "config": BASE},
                {"bench": {"--max-concurrency": -1}},
            ),
        ):
            found = self.talk(
                tool_chunks(("c1", "change_config", json.dumps(edits))),
                text_chunks("no"),
                page=deepcopy(page),
            )
            (event,) = found["tool_events"]
            self.assertFalse(event["ok"])
            self.assertNotIn("page_config", event)

    def test_options_are_searched_by_name_and_help(self):
        token = PAGE.set({"config": BASE})
        self.addCleanup(PAGE.reset, token)
        found = workbench.find_options({"query": "max_num"})
        self.assertEqual([o["name"] for o in found["options"]], ["--max-num-seqs"])

    def test_explains_layout_against_hardware_limits(self):
        with patch.object(
            workbench.explain,
            "answer",
            return_value={
                "trace_run": "run1",
                "measured_ms": 38.5,
                "software_ms": 11.2,
            },
        ) as exp:
            found = self.talk(
                tool_chunks(
                    ("c1", "explain_layout", '{"collection": "c1", "run": "run1"}')
                ),
                text_chunks("ok"),
            )
        exp.assert_called_once_with({"collection": "c1", "run": "run1"})
        self.assertEqual(found["tool_events"][0]["ok"], True)
