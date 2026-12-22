"""Windows-only loopback launcher. The Linux service keeps its own authentication."""

import argparse
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from http.cookies import SimpleCookie

if __package__:
    from . import studio
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import studio

SESSION = secrets.token_urlsafe(32)
EXPIRES = 0
DESK = None


ROOT = Path(__file__).resolve().parent
ADDRESS = ("127.0.0.1", 18990)
HOST = "localhost:18990"
PROFILES = {
    "cse8": ("CSE8.ps1", 18998),
    "cse17": ("CSE17.ps1", 19007),
    "wsl": ("Open-VAP.ps1", 18992),
}
LOCK = threading.Lock()
FAILURES = []
NONCE = secrets.token_urlsafe(32)


def verifier_path():
    return Path(os.environ["LOCALAPPDATA"]) / "VAP" / "control-verifier.json"


def derive(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 600000).hex()


def configure(password):
    if not password:
        raise ValueError("Empty passphrase")
    salt = secrets.token_bytes(16)
    dest = verifier_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps([salt.hex(), derive(password, salt)]), encoding="ascii")
    temp.replace(dest)


def verify(password):
    salt, expected = json.loads(verifier_path().read_text(encoding="ascii"))
    return hmac.compare_digest(derive(password, bytes.fromhex(salt)), expected)


def launch(target):
    script, port = PROFILES[target]
    result = subprocess.run(
        [
            str(
                Path(os.environ["SystemRoot"])
                / "System32/WindowsPowerShell/v1.0/powershell.exe"
            ),
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(ROOT / script),
            "-TicketOnly",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
        timeout=75,
        cwd=ROOT,
        check=True,
    )
    ticket = result.stdout.strip().decode("ascii")
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", ticket):
        raise ValueError("Invalid response")
    return f"http://127.0.0.1:{port}/open#{ticket}"


class Control(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(6)

    def send(self, code, data, content="application/json"):
        payload = (data if isinstance(data, str) else json.dumps(data)).encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", content + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; script-src 'nonce-"
            + NONCE
            + "'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        )
        if getattr(self, "grant", False):
            self.send_header(
                "Set-Cookie",
                f"vap_desk={SESSION}; Path=/studio; Max-Age=28800; HttpOnly; SameSite=Strict",
            )
        self.end_headers()
        self.wfile.write(payload)

    def authorized(self):
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get("vap_desk")
        return bool(
            cookie
            and time.monotonic() < EXPIRES
            and hmac.compare_digest(cookie.value, SESSION)
        )

    def desk(self):
        if not self.authorized():
            return self.send(401, {"message": "请重新登录 Windows 主控"})
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 16384:
                raise ValueError()
            data = json.loads(self.rfile.read(size))
            action = data["action"]
            target = data["target"]
            if target not in PROFILES:
                raise ValueError()
            if action == "session":
                result = {"ready": True}
            elif action == "history":
                result = DESK.history()
            elif action == "archive":
                result = DESK.report(data["id"])
            elif action == "node":
                result = {"url": launch(target)}
            elif action == "connect":
                result = DESK.connect(
                    target, studio.Node(target, PROFILES[target][1], launch(target))
                )
            elif action == "report":
                node, _, info = DESK.nodes[target]
                studio.require(
                    data["name"] in info["reports"], "请重新连接节点刷新报告"
                )
                result = node.call("library/scaling", {"report": data["name"]})
            elif action == "measure":
                node, _, info = DESK.nodes[target]
                runs = data["runs"]
                allowed = {r["run_dir"] for r in info["runs"] if r["timed"]}
                studio.require(
                    1 <= len(runs) <= 50 and all(i["run"] in allowed for i in runs),
                    "请选择当前机器的计时记录",
                )
                result = node.call(
                    "library/scaling", {"runs": runs, "hardware": node.name}
                )
            elif action == "preview":
                result = DESK.preview(target, data["params"])
            elif action == "start":
                result = DESK.start(target, data["id"])
            elif action == "halt":
                result = DESK.halt(data["id"])
            else:
                raise ValueError()
        except studio.Problem as e:
            return self.send(409, {"message": str(e)})
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            return self.send(400, {"message": "请检查参数、计时记录或重新连接节点"})
        except (OSError, subprocess.SubprocessError, studio.http.client.HTTPException):
            return self.send(
                503, {"message": "节点连接或存储失败，请检查 SSH 和本地服务"}
            )
        self.send(200, {"data": result})

    def do_GET(self):
        path = urlsplit(self.path).path
        if self.headers.get("Host") != HOST or path not in (
            "/",
            "/studio",
            "/studio/batches",
        ):
            return self.send(404, {})
        if path == "/studio/batches" and self.authorized():
            source = ROOT / "decisions.js"
            if not source.is_file():
                source = ROOT.parent / "public/decisions.js"
            html = (ROOT / "studio.html").read_text(encoding="utf8")
            for key, f in (
                ("STYLE", ROOT / "studio.css"),
                ("SHELL", source.parent / "shell.css"),
                ("DECISIONS", source),
                ("SCRIPT", ROOT / "studio.js"),
            ):
                html = html.replace("__" + key + "__", f.read_text(encoding="utf8"))
            return self.send(200, html.replace("__NONCE__", NONCE), "text/html")
        self.send(
            200,
            (ROOT / "control.html")
            .read_text(encoding="utf8")
            .replace("__NONCE__", NONCE),
            "text/html",
        )

    def do_POST(self):
        if (
            self.path not in ("/connect", "/studio/api")
            or self.headers.get("Host") != HOST
            or self.headers.get("Origin") != "http://" + HOST
            or self.headers.get("Content-Type") != "application/json"
            or self.headers.get("X-Vap-Control") != NONCE
        ):
            return self.send(403, {})
        if self.path == "/studio/api":
            return self.desk()
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 2048:
                raise ValueError()
            data = json.loads(self.rfile.read(size))
            password, target = data["password"], data["target"]
            if not isinstance(password, str) or target not in PROFILES:
                raise ValueError()
        except (ValueError, TypeError, KeyError):
            return self.send(400, {})
        if not LOCK.acquire(blocking=False):
            return self.send(409, {})
        try:
            now = time.monotonic()
            FAILURES[:] = [t for t in FAILURES if now - t < 60]
            if len(FAILURES) >= 5:
                return self.send(429, {})
            if not verify(password):
                FAILURES.append(now)
                return self.send(401, {})
            FAILURES.clear()
            global EXPIRES, DESK
            EXPIRES = time.monotonic() + 28800
            self.grant = True
            if DESK is None:
                DESK = studio.Coordinator(verifier_path().parent / "batches")
            url = (
                "/studio/batches?target=" + target
                if data.get("studio") is True
                else launch(target)
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            return self.send(503, {})
        finally:
            LOCK.release()
        self.send(200, {"url": url})


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--set-password", action="store_true")
    if args.parse_args().set_password:
        first = getpass.getpass("New VAP password: ")
        if not first or first != getpass.getpass("Confirm password: "):
            sys.exit("Passwords do not match")
        configure(first)
    else:
        with ThreadingHTTPServer(ADDRESS, Control) as server:
            server.serve_forever()
