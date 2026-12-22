import json
import os
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from vap.server import browser_launch, settings
from vap.server.handler import VAPConfigHandler


class BrowserLaunchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, VAP_BROWSER_LAUNCH="Open-VAP.cmd"))
        self.enterContext(patch.object(settings, "SERVER_BIND_HOST", "127.0.0.1"))
        self.enterContext(patch.object(browser_launch, "_PENDING", {}))
        server = self.enterContext(
            ThreadingHTTPServer(("127.0.0.1", 0), VAPConfigHandler)
        )
        self.port = server.server_port
        self.origin = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)

    def call(self, path, data=None, **headers):
        c = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            if data is None:
                c.request("GET", path, headers=headers)
            else:
                c.request(
                    "POST",
                    path,
                    json.dumps(data),
                    {"Content-Type": "application/json", **headers},
                )
            res = c.getresponse()
            return res.status, res.read().decode(), res.getheader("Set-Cookie")
        finally:
            c.close()

    def test_launch_is_single_use_and_requires_local_origin(self):
        status, body, _ = self.call("/")
        self.assertEqual(status, 200)
        self.assertIn("Open-VAP.cmd", body)
        self.assertIn("http://localhost:18990/?target=wsl", body)
        self.assertNotIn("配对码", body)
        self.assertEqual(self.call("/api/library")[0], 401)
        self.assertEqual(self.call("/api/launch/new", {})[0], 401)
        headers = {"X-VAP-Token": settings.SERVER_AUTH_TOKEN}
        status, raw, _ = self.call("/api/launch/new", {}, **headers)
        self.assertEqual(status, 200)
        data = json.loads(raw)
        path = "/api/launch/exchange"
        self.assertEqual(self.call(path, data, Origin="http://other")[0], 403)
        self.assertEqual(
            self.call(path, {"ticket": "invalid"}, Origin=self.origin)[0], 401
        )
        status, _, cookie = self.call(path, data, Origin=self.origin)
        self.assertEqual(status, 200)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        self.assertEqual(
            self.call("/public/workspace.html", Cookie=cookie.split(";")[0])[0], 200
        )
        self.assertEqual(self.call(path, data, Origin=self.origin)[0], 401)

    def test_launcher_is_served_on_root(self):
        headers = {"X-VAP-Token": settings.SERVER_AUTH_TOKEN}
        for path in ["/api/fabric", "/api/fabric/discover", "/api/fabric/link"]:
            self.assertEqual(
                self.call(path, None if path == "/api/fabric" else {})[0], 401
            )
        status, page, _ = self.call("/", **headers)
        self.assertEqual(status, 200)
        self.assertIn('id="machines"', page)
        self.assertIn('id="manyHosts"', page)
        self.assertIn('id="addServer"', page)
        for entry in (
            page,
            self.call("/public/workspace.html", **headers)[1],
            self.call("/public/index.html", **headers)[1],
        ):
            self.assertIn('src="/public/console.js"', entry)
            for view in ("console", "agent"):
                self.assertIn(f'href="/public/index.html#{view}"', entry)
        self.assertNotIn("模拟运行", page)
        self.assertIn('id="submitRun"', page)
        self.assertIn("/public/shell.css", page)
        self.assertNotIn("</style>", self.call("/public/launch.css", **headers)[1])
        for asset in ["launch.js", "launch.css", "index.html", "console.js"]:
            self.assertEqual(self.call("/public/" + asset, **headers)[0], 200)
        status, raw, _ = self.call("/api/fabric", **headers)
        self.assertEqual(status, 200)
        head = json.loads(raw)["head"]
        status, raw, _ = self.call(
            "/api/fabric/discover", {"kind": "gpu", "nodes": [head]}, **headers
        )
        self.assertEqual(status, 200)
        self.assertIsInstance(json.loads(raw)[0]["gpus"], list)

    def test_expired_ticket_and_wildcard_bind(self):
        ticket = browser_launch.issue()
        with patch.object(browser_launch.time, "monotonic", return_value=float("inf")):
            self.assertFalse(browser_launch.consume(ticket))
        with patch.object(settings, "SERVER_BIND_HOST", "0.0.0.0"):
            self.assertEqual(
                self.call(
                    "/api/launch/new", {}, **{"X-VAP-Token": settings.SERVER_AUTH_TOKEN}
                )[0],
                403,
            )
            self.assertEqual(self.call("/")[0], 401)
