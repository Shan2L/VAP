import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest import mock

from vap.server import batch, batch_rows, settings, state

BASE = {
    "model_cfg": {"model_name": "Qwen/Qwen3-0.6B", "model_path": "/models"},
    "host": "box",
    "container_cfg": {
        "image_name": "vllm",
        "image_tag": "1",
        "devices": ["/dev/dri/renderD128", "/dev/dri/renderD129"],
        "mounts": [],
        "env_vars": {"HF_TOKEN": "hf_private", "MODE": "a"},
    },
    "vllm_deploy_cfg": {
        "--host": "127.0.0.1",
        "--port": 8000,
        "--max-model-len": 2048,
        "--no-enable-prefix-caching": None,
        "-tp": 1,
    },
    "vllm_bench_cfg": {
        "--host": "127.0.0.1",
        "--port": 8000,
        "--dataset-name": "random",
        "--random-input-len": 256,
        "--random-output-len": 64,
        "--max-concurrency": 8,
        "--num-prompts": 32,
    },
    "profiler_cfg": json.loads(
        Path(__file__).parents[1].joinpath("example-config.json").read_text("utf-8")
    )["profiler_cfg"]
    | {"enable": False},
}


def option(name, kind="int", *aliases, off=False, choices=None):
    return {
        "name": name,
        "names": [name, *aliases],
        "kind": kind,
        "off": off,
        "choices": choices,
        "group": "",
        "default": None,
        "help": "",
    }


KNOWN = {
    "version": "1",
    "vllm": [
        option("--host", "text"),
        option("--port"),
        option("--model", "text"),
        option("--max-model-len", "text"),
        option("--max-num-seqs"),
        option("--tensor-parallel-size", "int", "-tp"),
        option("--gpu-memory-utilization", "float"),
        option("--dtype", "text", choices=["auto", "half"]),
        option(
            "--enable-prefix-caching", "switch", "--no-enable-prefix-caching", off=True
        ),
        option("--enforce-eager", "switch"),
    ],
    "bench": [
        option("--host", "text"),
        option("--port"),
        option("--dataset-name", "text", choices=["random", "hf"]),
        option("--random-input-len"),
        option("--random-output-len"),
        option("--max-concurrency"),
        option("--num-prompts"),
        option("--request-rate", "float"),
        option("--save-result", "switch"),
    ],
}


def row(**raw):
    return batch_rows.tidy(raw, KNOWN)


def fault(**raw):
    return batch_rows.faults(BASE, [row(**raw)], KNOWN)[0]


class RowTests(unittest.TestCase):
    def test_changes_replace_every_spelling_of_an_option(self):
        made = batch_rows.configure(
            BASE,
            row(
                vllm={"-tp": 2, "enable_prefix_caching": True, "--max-num-seqs": "64"},
                env={"MODE": "b"},
            ),
            KNOWN,
        )
        deploy = made["vllm_deploy_cfg"]
        self.assertNotIn("-tp", deploy)
        self.assertEqual(deploy["--tensor-parallel-size"], 2)
        self.assertNotIn("--no-enable-prefix-caching", deploy)
        self.assertIsNone(deploy["--enable-prefix-caching"])
        self.assertEqual(deploy["--max-num-seqs"], 64)
        self.assertEqual(made["container_cfg"]["env_vars"]["MODE"], "b")
        self.assertEqual(len(made["container_cfg"]["devices"]), 2)
        self.assertEqual(BASE["vllm_deploy_cfg"]["-tp"], 1)

    def test_switch_can_be_turned_off(self):
        self.assertEqual(
            row(vllm={"--no-enable-prefix-caching": None})["vllm"],
            {"--enable-prefix-caching": False},
        )
        made = batch_rows.configure(
            BASE, row(vllm={"--enable-prefix-caching": False}), KNOWN
        )
        self.assertIn("--no-enable-prefix-caching", made["vllm_deploy_cfg"])

    def test_one_card_run_takes_one_card(self):
        made = batch_rows.configure(BASE, row(), KNOWN)
        self.assertEqual(made["container_cfg"]["devices"], ["/dev/dri/renderD128"])

    def test_faults_name_the_cause(self):
        cases = {
            "没有参数 --max-num-sequences，是不是 --max-num-seqs": {
                "vllm": {"--max-num-sequences": 1}
            },
            "--max-num-seqs 要填整数": {"vllm": {"--max-num-seqs": "abc"}},
            "--dtype 只能选 auto、half": {"vllm": {"--dtype": "bf16"}},
            "--enforce-eager 只能是开": {"vllm": {"--enforce-eager": False}},
            "要 4 张卡，只选了 2 张": {"tp": 4},
            "--port 由 VAP 设置，不能改": {"vllm": {"--port": 9}},
            "要填写环境变量 HF_TOKEN": {"env": {"HF_TOKEN": None}},
            "--max-num-seqs 还没有填值": {"vllm": {"--max-num-seqs": ""}},
            "轮次要填 1 到 100 的整数": {"repeat": 0},
            "--max-num-seqs 必须大于 0": {"vllm": {"--max-num-seqs": -1}},
            "--max-concurrency 必须大于 0": {"concurrency": "-1"},
            "--random-input-len 不能是负数": {"bench": {"--random-input-len": -1}},
            "--max-model-len 必须大于 0，或填 -1 自动选择": {
                "vllm": {"--max-model-len": -2}
            },
        }
        for text, raw in cases.items():
            with self.subTest(text):
                self.assertEqual(fault(**raw), text)
        self.assertEqual(fault(vllm={"--max-model-len": -1}), "")
        self.assertIn("请求会全部失败", fault(bench={"--random-input-len": 4096}))
        self.assertEqual(
            fault(
                vllm={"--gpu-memory-utilization": 0.5}, bench={"--request-rate": "inf"}
            ),
            "",
        )

    def test_structure_errors(self):
        for raw in (
            {"concurency": 1},
            {"vllm": []},
            {"env": {"A B": 1}},
            {"tp": 1, "vllm": {"-tp": 2}},
            {"trace": "yes"},
            4,
        ):
            with self.subTest(raw), self.assertRaises(ValueError):
                batch_rows.tidy(raw, KNOWN)


class JsonTests(unittest.TestCase):
    def load(self, value):
        return batch_rows.load(
            value if isinstance(value, str) else json.dumps(value), BASE, KNOWN
        )

    def test_round_trip_without_secrets(self):
        rows = [
            row(vllm={"--max-num-seqs": 4}, env={"API_KEY": "x", "A": "1"}, repeat=3),
            row(tp=2, trace=True),
        ]
        made = batch_rows.dump("n", BASE, rows, KNOWN)
        text = json.dumps(made["data"])
        self.assertNotIn("hf_private", text)
        self.assertEqual(made["hidden"], ["API_KEY", "HF_TOKEN"])
        found = self.load(text)
        rows[0]["env"]["API_KEY"] = ""
        self.assertEqual(found["rows"], rows)
        self.assertEqual((found["name"], found["notes"]), ("n", []))

    def test_reports_where_the_text_is_broken(self):
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            self.load('[\n{"tp": 1,}]')
        for value in (
            "[]",
            "[1]",
            '[{"x": 1}]',
            {"version": 2, "experiments": [{}]},
            [{}] * 513,
            "[" * 100000,
        ):
            with self.subTest(str(value)[:20]), self.assertRaises(ValueError):
                self.load(value)

    def test_takes_a_configuration_of_the_launch_page(self):
        other = deepcopy(BASE)
        other["vllm_deploy_cfg"]["--max-num-seqs"] = 16
        other["container_cfg"]["env_vars"].pop("MODE")
        found = self.load(other)
        self.assertEqual(found["rows"][0]["vllm"], {"--max-num-seqs": 16})
        self.assertEqual(found["notes"], ["第 1 条没有写 MODE，会用这里的 a"])

    def test_tells_what_differs(self):
        found = self.load(
            {
                "shared": {"host": "other", "vllm": {"--max-model-len": 1024}},
                "experiments": [{"vllm": {"--port": 1}}],
            }
        )
        text = "\n".join(found["notes"])
        self.assertIn("机器是 other", text)
        self.assertIn("--max-model-len：文件里是 1024，这里是 2048", text)
        self.assertIn("--port 由 VAP 设置", text)
        self.assertEqual(found["rows"][0]["vllm"], {})


class RehearsalTests(unittest.TestCase):
    def probe(self, errors):
        with mock.patch.object(
            batch_rows, "_probe", return_value={"errors": errors}
        ) as called:
            return batch_rows.rehearse(BASE, [row(), row(tp=2)], KNOWN), called

    def test_passes_the_real_command_lines(self):
        said, called = self.probe([None, None, ["config", "no"]])
        self.assertEqual(said, {"errors": ["", "no"], "unsure": ""})
        jobs = called.call_args.args[2]
        self.assertEqual([j["cards"] for j in jobs], [1, 1, 2])
        self.assertIn("--save-result", jobs[0]["bench"])

    def test_does_not_blame_rows_when_the_base_cannot_be_judged(self):
        said, _ = self.probe(
            [["config", "odd image"], ["config", "odd image"], ["vllm", "bad"]]
        )
        self.assertEqual(said, {"errors": ["", "bad"], "unsure": "odd image"})


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.logs = self.home / "logs"
        self.logs.mkdir()
        self.started = []
        self.plan = []
        self.traces = True
        for target in (
            mock.patch.object(settings, "LOGS_DIR", self.logs),
            mock.patch.object(batch, "POLL_SECONDS", 0.001),
            mock.patch.object(batch_rows, "options", lambda *a, **k: KNOWN),
            mock.patch.object(
                batch_rows,
                "rehearse",
                lambda b, rows, k: {"errors": [""] * len(rows), "unsure": ""},
            ),
            mock.patch.object(batch, "save_temp_config", lambda config: config),
            mock.patch.object(state, "start_vap_run", self.run_one),
            mock.patch.object(
                state,
                "get_run_state_snapshot",
                lambda: {"running": False, "run_dir": None},
            ),
        ):
            self.enterContext(target)

    def run_one(self, config):
        folder = self.logs / f"run{len(self.started)}"
        folder.mkdir()
        self.started.append(config)
        failed, reason = self.plan.pop(0) if self.plan else (0, "")
        (folder / "state.json").write_text(json.dumps({"ok": not reason}))
        if reason:
            (folder / "vap_log.txt").write_text(
                f"[ERROR] VAP: 实验失败：RuntimeError: {reason}\n", "utf-8"
            )
        else:
            bench = {
                "num_prompts": 32,
                "completed": 32 - failed,
                "failed": failed,
                "output_throughput": 5.0,
                "errors": ["", "too long"],
            }
            (folder / "vllm_bench.json").write_text(json.dumps(bench))
        if config["profiler_cfg"]["enable"] and self.traces:
            (folder / "vllm-profile").mkdir()
            (folder / "vllm-profile" / "rank0.trace.json").write_text("{}")
        return {"run_dir": str(folder)}

    def add(self, rows, **body):
        item = batch.answer(
            {"action": "add", "name": "n", "config": BASE, "rows": rows, **body}
        )
        self.settle()
        return (
            batch.answer({"action": "get", "id": item["id"]}) if "id" in item else item
        )

    def settle(self):
        worker = batch._worker
        if worker:
            worker.join(5)
            self.assertFalse(worker.is_alive())

    def status(self, item):
        return [run["status"] for r in item["rows"] for run in r["runs"]]

    def test_runs_everything_and_appends(self):
        item = self.add([{"repeat": 2}, {"tp": 2}])
        self.assertEqual((item["state"], self.status(item)), ("idle", ["done"] * 3))
        more = self.add([{"vllm": {"--max-num-seqs": 4}}], id=item["id"])
        self.assertEqual((more["id"], self.status(more)), (item["id"], ["done"] * 4))
        self.assertEqual(self.started[-1]["vllm_deploy_cfg"]["--max-num-seqs"], 4)
        self.assertEqual(batch.answer({"action": "list"})["items"][0]["done"], 4)

    def test_a_collection_can_be_made_first_and_filled_later(self):
        item = batch.answer({"action": "create", "name": "mine", "config": BASE})
        self.assertEqual((item["state"], item["rows"], self.started), ("idle", [], []))
        self.assertEqual(batch.answer({"action": "list"})["items"][0]["runs"], 0)
        filled = self.add([{"tp": 2}], id=item["id"])
        self.assertEqual((filled["name"], self.status(filled)), ("mine", ["done"]))
        with self.assertRaisesRegex(ValueError, "不能删除"):
            batch.answer({"action": "delete", "id": item["id"]})
        other = batch.answer({"action": "create", "name": "empty", "config": BASE})
        batch.answer({"action": "delete", "id": other["id"]})
        self.assertEqual(
            [c["name"] for c in batch.answer({"action": "list"})["items"]], ["mine"]
        )
        with self.assertRaisesRegex(ValueError, "名字"):
            batch.answer({"action": "create", "name": " ", "config": BASE})

    def test_layouts_fit_the_model(self):
        def names(cards, **model):
            with mock.patch.object(batch_rows, "shape", return_value=model):
                found = batch.answer(
                    {"action": "layouts", "config": BASE, "cards": cards}
                )["layouts"]
            return [
                "".join(f"{k}{p[k]}" for k in ("tp", "pp", "dp") if p[k] > 1)
                + ("ep" if p["ep"] else "")
                for p in found
                if p["cards"] == cards
            ]

        dense = ["tp4", "dp4", "pp4", "tp2dp2", "tp2pp2", "pp2dp2"]
        self.assertEqual(names(4, heads=16, layers=40), dense)
        self.assertEqual(
            names(4, heads=2, layers=3), ["dp4", "tp2dp2", "tp2pp2", "pp2dp2"]
        )
        experts = names(4, heads=16, layers=40, experts=256)
        self.assertEqual(
            set(experts), {*dense, "tp4ep", "dp4ep", "tp2dp2ep", "tp2pp2ep", "pp2dp2ep"}
        )
        # The mix that may hang the cards is the last one.
        self.assertEqual(experts[-1], "tp2dp2ep")
        self.assertEqual(len(names(8, heads=16, layers=40, experts=256)), 19)
        self.assertEqual(names(3), ["tp3", "dp3", "pp3"])
        self.assertEqual(
            names(8, heads=24, kv_heads=6, layers=40),
            [
                n
                for n in names(8, heads=24, layers=40)
                if "tp4" not in n and "tp8" not in n
            ],
        )
        self.assertIn("tp4", names(4, heads=16, kv_heads=2, layers=40))
        self.assertNotIn("tp3ep", names(3, heads=12, layers=40, experts=256))

    def test_model_facts_are_read_from_its_folder(self):
        text = {
            "text_config": {
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "num_hidden_layers": 40,
                "num_experts": 256,
            }
        }
        facts = {"heads": 16, "kv_heads": 2, "layers": 40, "experts": 256}
        index = {"metadata": {"total_size": 700}, "weight_map": {}}
        for config, sizes, expected in (
            (text, index, facts | {"weights": 700}),
            (text, {}, facts),
            ("oops", index, {}),
        ):
            files = {"config.json": config, "model.safetensors.index.json": sizes}

            def read(host, command):
                self.assertEqual((host, command[0]), ("box", "cat"))
                folder, name = command[1].rsplit("/", 1)
                self.assertEqual(folder, "/models/Qwen/Qwen3-0.6B")
                return json.dumps(files[name]).encode()

            with (
                self.subTest(expected),
                mock.patch.dict(batch_rows._shapes, clear=True),
                mock.patch.object(batch_rows.ssh, "run", side_effect=read),
            ):
                self.assertEqual(batch_rows.shape(BASE), expected)

    def test_wrong_rows_start_nothing(self):
        item = self.add([{}, {"tp": 4}])
        self.assertEqual(item, {"errors": ["", "要 4 张卡，只选了 2 张"]})
        self.assertFalse(self.started or batch.answer({"action": "list"})["items"])

    def test_failed_requests_are_a_failure_and_the_rest_goes_on(self):
        self.plan = [(32, ""), (0, "no memory"), (0, "")]
        item = self.add([{"repeat": 3}])
        runs = item["rows"][0]["runs"]
        self.assertEqual(self.status(item), ["failed", "failed", "done"])
        self.assertEqual(runs[0]["error"], "32 个请求失败：too long")
        self.assertEqual(runs[1]["error"], "no memory")
        again = batch.answer(
            {"action": "retry", "id": item["id"], "row": item["rows"][0]["id"]}
        )
        self.settle()
        self.assertEqual(
            self.status(batch.answer({"action": "get", "id": again["id"]})),
            ["done"] * 3,
        )

    def test_pauses_after_three_failures_in_a_row(self):
        self.plan = [(0, "x")] * 9
        item = self.add([{"repeat": 5}])
        self.assertEqual(self.status(item), ["failed"] * 3 + ["pending"] * 2)
        self.assertEqual(item["state"], "paused")
        self.assertIn("连续 3 次失败", item["note"])

    def test_layouts_that_do_not_fit_do_not_pause_the_rest(self):
        full = "显存用完了。没有发现其他程序占用，请多选几张卡"
        refused = "vLLM exited (code 1) before becoming ready：ValueError: No available memory"
        self.plan = [(0, full), (0, refused)] * 2
        item = self.add([{"vllm": {"--max-num-seqs": n}} for n in range(1, 7)])
        self.assertEqual(
            (item["state"], self.status(item)), ("idle", ["failed"] * 4 + ["done"] * 2)
        )
        # The same one again will not fit either.
        self.plan = [(0, full)] * 9
        item = self.add([{"repeat": 6}])
        self.assertEqual(
            (item["state"], self.status(item)),
            ("paused", ["failed"] * 4 + ["pending"] * 2),
        )

    def test_cause_of_wrong_arguments_comes_from_the_vllm_log(self):
        folder = self.logs / "x"
        folder.mkdir()
        (folder / "vap_log.txt").write_text(
            "VAP: 实验失败：RuntimeError: vLLM exited (code 2) before becoming ready\n",
            "utf-8",
        )
        (folder / "vllm_deploy.log").write_text(
            "vllm: error: argument --a: invalid int value: 'b'\n"
        )
        self.assertEqual(
            batch.verdict(folder)["error"], "argument --a: invalid int value: 'b'"
        )

    def test_continues_after_a_restart(self):
        item = self.add([{"repeat": 2}])
        item["rows"][0]["runs"] = [
            {"status": "running", "run": "run0"},
            {"status": "pending"},
        ]
        item["state"] = "running"
        batch._save(item)
        batch.resume()
        self.settle()
        found = batch.answer({"action": "get", "id": item["id"]})
        self.assertEqual(self.status(found), ["done", "done"])
        self.assertEqual(found["rows"][0]["runs"][0]["run"], "run0")
        self.assertEqual(len(self.started), 3)

    def traced(self):
        return [config["profiler_cfg"]["enable"] for config in self.started]

    def test_trace_is_captured_once_and_only_where_asked(self):
        config = deepcopy(BASE)
        config["profiler_cfg"]["enable"] = True
        item = self.add([{"repeat": 2}, {"repeat": 2, "trace": True}], config=config)
        self.assertEqual(self.traced(), [False, False, True, False])
        self.assertEqual(item["rows"][1]["runs"][0]["trace_state"], "ready")

    def test_trace_can_be_added_later(self):
        item = self.add([{}])
        ask = {"action": "trace", "id": item["id"], "row": item["rows"][0]["id"]}
        self.traces = False
        batch.answer(ask)
        self.settle()
        runs = batch.answer({"action": "get", "id": item["id"]})["rows"][0]["runs"]
        self.assertEqual((len(runs), runs[1]["trace_state"]), (2, "missing"))
        self.traces = True
        batch.answer(ask)
        self.settle()
        runs = batch.answer({"action": "get", "id": item["id"]})["rows"][0]["runs"]
        self.assertEqual(
            (len(runs), runs[1]["trace_state"], runs[1]["extra"]), (2, "ready", True)
        )
        self.assertEqual(self.traced(), [False, True, True])
        with self.assertRaisesRegex(ValueError, "已经有"):
            batch.answer(ask)

    def test_a_lost_trace_keeps_the_measured_speed(self):
        folder = self.logs / "x"
        folder.mkdir()
        (folder / "state.json").write_text(json.dumps({"ok": False}))
        (folder / "vap_log.txt").write_text(
            "实验失败：RuntimeError: no trace\n", "utf-8"
        )
        bench = {"num_prompts": 4, "completed": 4, "output_throughput": 5.0}
        (folder / "vllm_bench.json").write_text(json.dumps(bench))
        self.assertEqual(batch.verdict(folder, True)["status"], "failed")
        (folder / "progress.log").write_text(
            "Timed benchmark finished (profiler off)\n"
        )
        found = batch.verdict(folder, True)
        self.assertEqual((found["status"], found["trace_state"]), ("done", "missing"))
        self.assertEqual((found["tok_s"], found["trace_error"]), (5.0, "no trace"))
        self.assertEqual(batch.verdict(folder)["status"], "failed")

    def test_retry_keeps_the_trace(self):
        self.plan = [(0, "x")]
        item = self.add([{"trace": True}])
        batch.answer(
            {"action": "retry", "id": item["id"], "row": item["rows"][0]["id"]}
        )
        self.settle()
        self.assertEqual(self.traced(), [True, True])

    def test_only_untouched_rows_can_be_removed(self):
        item = self.add([{}])
        with self.assertRaises(ValueError):
            batch.answer(
                {"action": "remove", "id": item["id"], "row": item["rows"][0]["id"]}
            )
        for key in ("../x", None, "a" * 32):
            with self.assertRaises(ValueError):
                batch.answer({"action": "get", "id": key})


if __name__ == "__main__":
    unittest.main()
