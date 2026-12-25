import gzip
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vap.analysis.attribution import run_model_info
from vap.config import VAPConfig
from vap.remote import driver, pipeline, ssh
from vap.runtime_paths import ASSET_DIR
from vap.validation import validate_config_payload

SSH_CONFIG = """
Host *
    ServerAliveInterval 30
Host BOX_12
    HostName box-12.amd.com
Host BOX_2 box-2
    HostName box-2.amd.com
Host Lab
    HostName 10.1.2.3
Host BOX_12_jump
    HostName box-12.amd.com
"""


def payload(**profiler):
    data = json.loads((ASSET_DIR / "example-config.json").read_text("utf-8"))
    data["host"] = "box-12"
    data["distributed_cfg"] = {"enable": False, "worker_nodes": [], "ray_port": 6379}
    data["vllm_deploy_cfg"].update({"-tp": 1, "-pp": 1})
    data["profiler_cfg"].update(profiler)
    return data


def archive(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo("log/" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return stream.getvalue()


class SshTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(ssh, "ssh_text", return_value=SSH_CONFIG))
        self.enterContext(patch.object(ssh, "working", {}))

    def test_machines_are_grouped_by_address_and_sorted_naturally(self):
        machines = ssh.machines()
        self.assertEqual(list(machines), ["box-2", "box-12", "lab"])
        self.assertEqual(machines["box-12"], ["BOX_12", "BOX_12_jump"])
        self.assertEqual(ssh.resolve(" Box-12.AMD.com. "), "box-12")
        self.assertEqual(ssh.resolve("BOX_12_jump"), "box-12")
        self.assertEqual(ssh.resolve("not-listed"), "not-listed")
        for name in ("", "-oProxyCommand=x", "a b", "a;b"):
            with self.assertRaises(ValueError):
                ssh.resolve(name)

    def test_aliases_are_tried_in_turn_and_the_working_one_is_kept(self):
        def once(alias, *_):
            code = 0 if alias == "BOX_12_jump" else 255
            return subprocess.CompletedProcess([], code, b"ok", b"Permission denied")

        with patch.object(ssh, "_once", side_effect=once) as call:
            self.assertEqual(ssh.run("box-12", "true"), b"ok")
            self.assertEqual(ssh.run("box-12", "true"), b"ok")
            self.assertEqual(call.call_count, 3)
            with self.assertRaisesRegex(ssh.Unreachable, "免密"):
                ssh.run("box-2", "true")

    def test_a_remote_failure_is_not_a_lost_connection(self):
        done = subprocess.CompletedProcess([], 1, b"", b"No such image")
        with patch.object(ssh, "_once", return_value=done):
            with self.assertRaisesRegex(ssh.CommandFailed, "No such image"):
                ssh.run("box-2", "docker start x")


class RemotePipelineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(ssh, "ssh_text", return_value=SSH_CONFIG))
        self.enterContext(patch.object(pipeline, "POLL_SECONDS", 0))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.calls = []

    def make(self, **profiler):
        config = VAPConfig.model_validate(payload(**profiler))
        return pipeline.RemotePipeline(config, str(self.folder), "run1")

    def answer(self, results, lose=(), logs=None):
        """A machine whose container has already finished."""
        lost = list(lose)

        def run(host, command, *, data=None, output=None, timeout=60):
            text = command if isinstance(command, str) else " ".join(command)
            self.calls.append(text)
            for word in lost:
                if word in text:
                    lost.remove(word)
                    raise ssh.Unreachable("down")
            if text == "python3 -":
                return b"[]"
            if text.startswith("docker create"):
                return b"warning\nabc123\n"
            if text.startswith("docker inspect"):
                text = logs or json.dumps({"progress.log": "vLLM is ready\npartial"})
                return f"exited 0\n{text}\n".encode()
            if text.startswith("docker cp abc123"):
                output.write_bytes(archive(results))
            return b""

        return patch.object(ssh, "run", side_effect=run)

    def test_run_survives_lost_connections_and_leaves_nothing_behind(self):
        results = {"state.json": b'{"ok": true}', "vllm_bench.json": b"{}"}
        with self.answer(results, ("docker inspect", "docker cp abc", "docker rm")):
            self.make(enable=False).run_pipeline()
        self.assertEqual((self.folder / "vllm_bench.json").read_bytes(), b"{}")
        self.assertFalse((self.folder / "remote.json").exists())
        self.assertFalse((self.folder / "remote.tar").exists())
        self.assertTrue(self.calls[-1].startswith("docker rm -f abc123"))

    def test_logs_cut_off_by_the_end_of_the_container_do_not_lose_the_run(self):
        results = {"state.json": b'{"ok": true}', "vllm_bench.json": b"{}"}
        with self.answer(results, logs='{"progress.log": "vLLM is re'):
            self.make(enable=False).run_pipeline()
        self.assertTrue((self.folder / "vllm_bench.json").is_file())
        self.assertTrue(self.calls[-1].startswith("docker rm -f abc123"))

    def test_restarted_controller_follows_the_same_container(self):
        record = {"host": "box-12", "container": "abc123"}
        (self.folder / "remote.json").write_text(json.dumps(record))
        with self.answer({"state.json": b'{"ok": true}'}):
            self.make(enable=False).run_pipeline()
        self.assertFalse(any("docker create" in call for call in self.calls))

    def test_stop_removes_the_container(self):
        (self.folder / "stop").touch()
        with self.answer({}), self.assertRaises(SystemExit) as stopped:
            self.make(enable=False).run_pipeline()
        self.assertEqual(stopped.exception.code, 143)
        self.assertTrue(self.calls[-1].startswith("docker rm -f abc123"))

    def test_failure_inside_the_container_is_reported_after_fetching(self):
        state = {"ok": False, "error": "vLLM exited (code 1)"}
        with self.answer({"state.json": json.dumps(state).encode()}):
            with self.assertRaisesRegex(RuntimeError, "vLLM exited"):
                self.make(enable=False).run_pipeline()

    def explain(self, users):
        """The failure of 2026-12-22, when another job took the cards mid-start."""
        (self.folder / "vllm_deploy.log").write_text(
            "(Worker pid=9) ERROR ValueError: Free memory on device cuda:1 "
            "(28.49/31.86 GiB) on startup is less than desired GPU memory "
            "utilization (0.9, 28.67 GiB). Decrease GPU memory utilization\n"
            "RuntimeError: Engine core initialization failed.\n"
        )
        reply = json.dumps(users).encode()
        with patch.object(ssh, "run", return_value=reply):
            return self.make()._explain("RuntimeError: vLLM exited (code 1)\nlog")

    def test_programs_on_the_selected_cards_are_named(self):
        def user(name):
            return [{"pid": 1, "user": name, "gib": 28.5, "program": "/opt/x/python"}]

        text = self.explain({"renderD132": user("ann"), "renderD99": user("bob")})
        self.assertIn("28.67", text)
        self.assertIn("ann 的 /opt/x/python（renderD132，共 28.5 GiB）", text)
        self.assertNotIn("bob", text)

    def test_free_cards_lead_to_a_smaller_memory_share(self):
        text = self.explain({})
        self.assertIn("没有发现其他程序", text)
        self.assertIn("0.88", text)

    def test_other_start_failures_show_their_first_error(self):
        (self.folder / "vllm_deploy.log").write_text(
            "ValueError: unknown architecture X\nRuntimeError: Engine core failed\n"
        )
        text = self.make()._explain("RuntimeError: vLLM exited (code 1)\nmore")
        self.assertIn("unknown architecture X", text)
        self.assertNotIn("Engine core", text)

    def test_busy_machine_is_refused_before_a_container_is_created(self):
        problems = json.dumps(
            [{"name": "GPU", "ok": False, "message": "renderD128 已被占用"}]
        ).encode()
        with patch.object(ssh, "run", return_value=problems) as run:
            with self.assertRaisesRegex(RuntimeError, "renderD128"):
                self.make().run_pipeline()
        self.assertEqual(run.call_count, 1)

    def test_container_keeps_linux_paths_and_other_vaps_leave_it_alone(self):
        job = self.make()
        command = job.create_command()
        self.assertEqual(job.plan()["serve"][0], "/tmp/vap/models/Qwen/Qwen3.6-35B-A3B")
        self.assertIn("com.vap.controller.run=run1", command)
        self.assertNotIn("com.vap.managed", " ".join(command))
        self.assertNotIn("--rm", command)
        self.assertEqual(command[-1], "/vap/driver.py")

    def test_host_excludes_multi_machine_runs(self):
        data = payload()
        self.assertTrue(validate_config_payload(data)["valid"])
        data["distributed_cfg"].update(enable=True, worker_nodes=["box-2"])
        self.assertFalse(validate_config_payload(data)["valid"])
        data["distributed_cfg"]["enable"] = False
        data["host"] = "-oProxyCommand=x"
        self.assertFalse(validate_config_payload(data)["valid"])


FAKE_VLLM = """#!{python}
import signal, sys, time
from pathlib import Path
out = Path({out!r})
if sys.argv[1] == "serve":
    if "crash" in sys.argv:
        sys.exit(3)
    time.sleep(60)
elif "profiled" in sys.argv:
    (out / "vllm-profile" / "rank0.1.pt.trace.json").write_text("[]")
elif "endless" in sys.argv:
    (out / "vllm-profile" / "rank0.1.pt.trace.json").write_text("[]")
    time.sleep(60)
print(sys.argv)
"""


@unittest.skipIf(os.name == "nt", "the driver only runs inside Linux containers")
class DriverTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.out = root / "log"
        self.out.mkdir()
        program = root / "vllm"
        program.write_text(FAKE_VLLM.format(python=sys.executable, out=str(self.out)))
        program.chmod(0o755)
        path = f"{root}:{os.environ['PATH']}"
        self.enterContext(patch.dict(os.environ, PATH=path))
        self.enterContext(patch.object(driver, "OUT", self.out))
        self.enterContext(patch.object(driver, "PROFILE", self.out / "vllm-profile"))
        self.enterContext(patch.object(driver, "PLAN", root / "plan.json"))
        self.posts = posts = []

        class Api(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                posts.append(self.path)
                self.do_GET()

            def log_message(self, *_):
                pass

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Api))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def drive(self, serve, port, load="profiled"):
        plan = dict(serve=serve, bench=["timed"], profiled=[load], manual=True)
        plan["warmup"] = ["warm"]
        plan.update(port=port, ranks=1, ready_timeout=20, autotune="print('[]')")
        plan["rank_pattern"] = pipeline.RANK_PATTERN.pattern
        driver.PLAN.write_text(json.dumps(plan))
        code = driver.main()
        return code, json.loads((self.out / "state.json").read_text())

    def test_full_workload(self):
        model = self.out.parent / "model"
        model.mkdir()
        (model / "config.json").write_text('{"num_hidden_layers": 28}')
        code, state = self.drive([str(model)], self.port)
        self.assertEqual((code, state), (0, {"ok": True, "error": ""}))
        self.assertEqual(self.posts, ["/start_profile", "/stop_profile"])
        # The controller cannot read the model directory of another machine.
        self.assertEqual(run_model_info(self.out)["num_layers"], None)
        (self.out / "config.json").write_text(json.dumps(payload()))
        self.assertEqual(run_model_info(self.out)["num_layers"], 28)
        self.assertIn("timed", (self.out / "vllm_bench.log").read_text())
        self.assertIn("warm", (self.out / "vllm_bench_warmup.log").read_text())
        told = (self.out / "progress.log").read_text()
        self.assertLess(told.index("Warm-up finished"), told.index("Timed benchmark"))
        self.assertNotIn("warm-up", run_model_info(self.out)["workload"])
        (self.out / "vap_log.txt").write_text(told)
        self.assertEqual(run_model_info(self.out)["workload"]["warm-up"], "yes")
        self.assertIn("rank traces", (self.out / "progress.log").read_text())

    def test_vllm_stops_once_the_traces_are_complete(self):
        start = time.monotonic()
        code, state = self.drive(["model"], self.port, "endless")
        self.assertEqual((code, state["ok"]), (0, True))
        self.assertLess(time.monotonic() - start, 30)
        self.assertEqual(self.posts, ["/start_profile"])

    def test_partly_written_trace_is_not_complete(self):
        path = self.out / "rank0.1.pt.trace.json.gz"
        data = gzip.compress(b"[1, 2, 3]" * 1000)
        path.write_bytes(data[:-9])
        self.assertFalse(driver.is_whole(path))
        path.write_bytes(data)
        self.assertTrue(driver.is_whole(path))

    def test_server_crash_is_explained(self):
        code, state = self.drive(["crash"], 9)
        self.assertEqual(code, 1)
        self.assertIn("exited (code 3)", state["error"])


if __name__ == "__main__":
    unittest.main()
