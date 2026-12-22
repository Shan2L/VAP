import json
import os
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from tempfile import TemporaryDirectory
from unittest.mock import patch

from windows import control


class WindowsControlTests(unittest.TestCase):
    def setUp(self):
        local = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=local))
        self.enterContext(patch.object(control, "FAILURES", []))
        self.launch = self.enterContext(
            patch.object(control, "launch", return_value="stub")
        )
        self.server = self.enterContext(
            ThreadingHTTPServer(("127.0.0.1", 0), control.Control)
        )
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        control.configure("test-only-password")

    def post(self, password="test-only-password", target="cse8", **override):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        try:
            headers = {
                "Host": control.HOST,
                "Origin": "http://" + control.HOST,
                "Content-Type": "application/json",
                "X-Vap-Control": control.NONCE,
                **override,
            }
            conn.request(
                "POST",
                "/connect",
                json.dumps(dict(password=password, target=target)),
                headers,
            )
            res = conn.getresponse()
            res.read()
            return res.status
        finally:
            conn.close()

    def test_launch_only_after_local_auth(self):
        self.assertNotIn("test-only-password", control.verifier_path().read_text())
        self.assertEqual(self.post(Origin="http://other"), 403)
        self.assertEqual(self.post(Host="other"), 403)
        self.assertEqual(self.post(**{"X-Vap-Control": "bad"}), 403)
        self.assertEqual(self.post(target="some-other-host"), 400)
        self.assertEqual(self.post("incorrect"), 401)
        self.launch.assert_not_called()
        self.assertEqual(self.post(), 200)
        self.launch.assert_called_once_with("cse8")

    def test_second_head_uses_independent_adapter(self):
        self.assertEqual(control.PROFILES["cse17"], ("CSE17.ps1", 19007))
        self.assertEqual(self.post(target="cse17"), 200)
        self.launch.assert_called_once_with("cse17")

    def test_throttle(self):
        for _ in range(5):
            self.assertEqual(self.post("invalid"), 401)
        self.assertEqual(self.post(), 429)
        self.launch.assert_not_called()

    def test_desk_requires_login_and_does_not_dispatch_on_entry(self):
        headers = {
            "Host": control.HOST,
            "Origin": "http://" + control.HOST,
            "Content-Type": "application/json",
            "X-Vap-Control": control.NONCE,
        }
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        self.addCleanup(conn.close)

        def send(path, data):
            conn.request("POST", path, json.dumps(data), headers)
            response = conn.getresponse()
            return response, json.loads(response.read())

        payload = dict(action="history", target="cse8")
        self.assertEqual(send("/studio/api", payload)[0].status, 401)
        with patch.object(control, "DESK", None), patch.object(control, "EXPIRES", 0):
            r, data = send(
                "/connect",
                dict(studio=True, target="cse8", password="test-only-password"),
            )
            self.assertEqual(data["url"], "/studio/batches?target=cse8")
            headers["Cookie"] = r.getheader("Set-Cookie").split(";")[0]
            self.assertEqual(
                send("/studio/api", dict(target="cse8", action="session"))[1]["data"],
                {"ready": True},
            )

            def read_page(path):
                conn.request("GET", path, headers=headers)
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                return response.read().decode()

            # A batch session must never hijack the normal experiment entry.
            root = read_page("/")
            self.assertEqual(root, read_page("/studio?target=cse17"))
            self.assertIn("连接并打开", root)
            self.assertNotIn('id="sequence"', root)
            batch = read_page(data["url"])
            self.assertIn('id="sequence"', batch)
            self.assertIn("--vap-page:", batch)
            self.assertNotIn("__SHELL__", batch)
            self.assertEqual(send("/studio/api", payload)[1]["data"], [])
            self.assertEqual(
                send("/studio/api", dict(action="run", target="cse8"))[0].status, 400
            )
            self.launch.assert_not_called()
