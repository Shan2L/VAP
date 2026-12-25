import io
import json
import os
import subprocess
import threading
import time
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vap.remote import ssh
from vap.server import checks, fabric, login, settings, state
from vap.server.handler import VAPConfigHandler


class LoginTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(login, "PATH", folder / "verifier.json"))
        self.enterContext(patch.object(login, "_FAILURES", []))
        self.enterContext(patch.object(VAPConfigHandler, "log_message"))
        server = self.enterContext(
            ThreadingHTTPServer(("127.0.0.1", 0), VAPConfigHandler)
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def call(self, path, body=None, **headers):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            if body is not None:
                headers = {"Content-Type": "application/json", **headers}
                conn.request("POST", path, json.dumps(body), headers)
            else:
                conn.request("GET", path, headers=headers)
            response = conn.getresponse()
            text = response.read().decode("utf-8")
            return response.status, text, response.getheader("Set-Cookie")
        finally:
            conn.close()

    def test_visitors_see_only_the_login_page_until_they_sign_in(self):
        self.assertEqual(self.call("/")[0], 401)
        with self.assertRaises(ValueError):
            login.configure("short")
        login.configure("a long password")
        self.assertNotIn("a long password", login.PATH.read_text())
        for path in ("/", "/public/workspace.html", "/public/launch.html"):
            status, page, cookie = self.call(path)
            self.assertEqual((status, cookie), (200, None))
            self.assertIn('id="password"', page)
        # The texts of the login page itself.
        for path in ("/public/language.js", "/public/english.js"):
            self.assertEqual(self.call(path)[0], 200)
        for path in ("/api/fabric", "/public/launch.js", "/api/config"):
            self.assertEqual(self.call(path)[0], 401)
        self.assertEqual(self.call("/api/run", {})[0], 401)
        good = {"password": "a long password"}
        self.assertEqual(
            self.call("/api/login", good, Origin="http://elsewhere")[0], 403
        )
        self.assertEqual(self.call("/api/login", {"password": 1})[0], 400)
        status, _, cookie = self.call("/api/login", good)
        self.assertEqual(status, 200)
        self.assertIn("HttpOnly", cookie)
        cookie = cookie.split(";")[0]
        self.assertIn('id="connect"', self.call("/", Cookie=cookie)[1])
        self.assertEqual(self.call("/api/fabric", Cookie=cookie)[0], 200)

    def test_guessing_is_slowed_down(self):
        login.configure("a long password")
        with patch.object(login, "verify", side_effect=lambda p: p == "right") as check:
            for _ in range(login.PER_CLIENT):
                self.assertEqual(self.call("/api/login", {"password": "wrong"})[0], 401)
            self.assertEqual(self.call("/api/login", {"password": "right"})[0], 429)
        self.assertEqual(check.call_count, login.PER_CLIENT)


class MachineTests(unittest.TestCase):
    def test_any_machine_can_be_probed_over_ssh(self):
        body = {"kind": "gpu", "nodes": ["Box-1.amd.com"], "workers": []}
        with (
            patch.object(ssh, "ssh_text", return_value=""),
            patch.object(ssh, "run", return_value=b'{"gpus": []}') as run,
        ):
            self.assertEqual(fabric.discover(body), [{"gpus": []}])
            self.assertEqual(run.call_args.args[0], "box-1")
            run.side_effect = ssh.Unreachable("box-1 还没有免密登录")
            self.assertIn("免密", fabric.discover(body)[0]["error"])

    def test_this_computer_is_used_without_ssh(self):
        with patch.object(ssh, "is_local", return_value=True):
            if os.name == "posix":
                self.assertEqual(ssh.run("here", ["echo", "a  b"]), b"a  b\n")

    def test_resources_are_checked_on_the_selected_machine(self):
        config = json.loads(settings.DEFAULT_CONFIG_PATH.read_text("utf-8"))
        config.update(host="box-1", distributed_cfg=None)
        found = [{"name": "GPU", "ok": False, "message": "renderD128 已被占用"}]
        with patch.object(checks, "inspect", return_value=found):
            result = checks.check_config_resources(config)
        self.assertEqual(result, {"valid": False, "checks": found})
        self.assertEqual(checks.check_config_ports(config)["ports"], [])
        with patch.object(checks, "inspect", side_effect=ssh.Unreachable("断开")):
            self.assertFalse(checks.check_config_resources(config)["valid"])


class FollowerTests(unittest.TestCase):
    def setUp(self):
        self.logs = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(settings, "LOGS_DIR", self.logs))
        self.enterContext(patch.dict(settings.RUN_STATE))
        self.run = self.logs / "20261222_120000_abc"
        self.run.mkdir()
        (self.run / "config.json").write_text('{"host": "box-1"}')

    def test_unfinished_run_is_followed_after_a_restart_and_can_be_stopped(self):
        self.assertFalse(state.resume_remote_run())
        (self.run / "remote.json").write_text("{}")
        ended = threading.Event()

        class Process:
            pid = 7
            stdout = io.StringIO("")

            def poll(self):
                return 0 if ended.is_set() else None

            def wait(self, timeout=None):
                ended.wait(5)
                return 143

        with patch.object(state, "_start_follower", return_value=Process()) as start:
            self.assertTrue(state.resume_remote_run())
        self.assertEqual(start.call_args.args[0], ["resume", str(self.run)])
        snapshot = state.get_run_state_snapshot()
        self.assertTrue(snapshot["running"])
        self.assertEqual(snapshot["host"], "box-1")
        self.assertNotIn("\\", snapshot["run_dir"])
        with patch.object(state, "terminate_run_process") as kill:
            state.cleanup_active_run_on_server_exit()
            self.assertFalse((self.run / "stop").exists())
            state.stop_vap_run()
            kill.assert_not_called()
        self.assertTrue((self.run / "stop").exists())
        ended.set()

    def test_follower_ends_when_the_server_is_gone(self):
        slow = "import time; print('up', flush=True); time.sleep(60)"
        code = (
            "import threading; from vap.main import _end_with_parent;"
            "threading.Thread(target=_end_with_parent, daemon=True).start();" + slow
        )
        options = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        options["cwd"] = str(state.APP_DIR)
        # A run that finishes normally must not be reported as failed.
        done = subprocess.Popen(
            [state.sys.executable, "-c", code.replace("sleep(60)", "sleep(0.5)")],
            **options,
        )
        self.assertEqual(done.wait(timeout=30), 0)
        done.stdin.close()
        done.stdout.close()
        process = subprocess.Popen([state.sys.executable, "-c", code], **options)
        self.assertEqual(process.stdout.readline().strip(), b"up")
        started = time.monotonic()
        process.stdin.close()
        self.assertEqual(process.wait(timeout=20), 75)
        self.assertLess(time.monotonic() - started, 20)
        process.stdout.close()


if __name__ == "__main__":
    unittest.main()
