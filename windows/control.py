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
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.headers.get("Host") != HOST or urlsplit(self.path).path != "/":
            return self.send(404, {})
        self.send(
            200,
            (ROOT / "control.html")
            .read_text(encoding="utf8")
            .replace("__NONCE__", NONCE),
            "text/html",
        )

    def do_POST(self):
        if (
            self.path != "/connect"
            or self.headers.get("Host") != HOST
            or self.headers.get("Origin") != "http://" + HOST
            or self.headers.get("Content-Type") != "application/json"
            or self.headers.get("X-Vap-Control") != NONCE
        ):
            return self.send(403, {})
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
            url = launch(target)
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
