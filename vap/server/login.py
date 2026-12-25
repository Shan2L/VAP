"""Password login of the control page; one password, one set of rights."""

import getpass
import hashlib
import hmac
import json
import secrets
import threading
import time
from http import HTTPStatus

from vap.runtime_paths import VAP_HOME
from vap.server.auth import same_origin_allowed

PATH = VAP_HOME / "control-verifier.json"
WINDOW_SEC = 60
PER_CLIENT = 5
TOTAL = 30
_LOCK = threading.Lock()
_FAILURES: list[tuple[float, str]] = []


def _derive(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 600000).hex()


def enabled() -> bool:
    return PATH.is_file()


def configure(password: str) -> None:
    if len(password) < 8:
        raise ValueError("口令至少 8 个字符")
    salt = secrets.token_bytes(16)
    temp = PATH.with_suffix(".tmp")
    temp.write_text(json.dumps([salt.hex(), _derive(password, salt)]), encoding="ascii")
    temp.chmod(0o600)
    temp.replace(PATH)


def prompt() -> None:
    first = getpass.getpass("New VAP password: ")
    if first != getpass.getpass("Confirm password: "):
        raise SystemExit("Passwords do not match")
    try:
        configure(first)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    print("Password saved. Restart VAP to sign out everyone.")


def verify(password: str) -> bool:
    salt, expected = json.loads(PATH.read_text(encoding="ascii"))
    return hmac.compare_digest(_derive(password, bytes.fromhex(salt)), expected)


def post(handler) -> None:
    client = handler.client_address[0]
    kind = handler.headers.get("Content-Type", "").split(";")[0]
    if (
        not enabled()
        or kind != "application/json"
        or not same_origin_allowed(
            handler.headers.get("Origin"), handler.headers.get("Host")
        )
    ):
        return handler.send_json({"ready": False}, HTTPStatus.FORBIDDEN)
    try:
        password = handler.read_json_body()["password"]
        if not isinstance(password, str) or len(password) > 256:
            raise ValueError
    except (ValueError, KeyError):
        return handler.send_json({"ready": False}, HTTPStatus.BAD_REQUEST)
    # One slow hash at a time, so guesses cannot be tried in parallel.
    with _LOCK:
        now = time.monotonic()
        _FAILURES[:] = [f for f in _FAILURES if now - f[0] < WINDOW_SEC]
        mine = sum(1 for _, address in _FAILURES if address == client)
        if mine >= PER_CLIENT or len(_FAILURES) >= TOTAL:
            return handler.send_json({"ready": False}, HTTPStatus.TOO_MANY_REQUESTS)
        if not verify(password):
            _FAILURES.append((now, client))
            return handler.send_json({"ready": False}, HTTPStatus.UNAUTHORIZED)
    handler._issue_auth_cookie = True
    handler.send_json({"ready": True})
