"""Signing in to machines from the web page."""

from __future__ import annotations

import re
from typing import Any

from vap.remote import known, signin, ssh
from vap.server import machine_test, settings, state

USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@\\-]{0,127}\$?")
FINGERPRINT = re.compile(r"SHA256:[A-Za-z0-9+/=]{20,100}")


def listing() -> list[dict[str, Any]]:
    """Known machines, the last used one first."""
    rows = [{"host": host, **facts} for host, facts in known.load().items()]
    return sorted(rows, key=lambda row: row.get("last", 0), reverse=True)


def sign_in(body: dict[str, Any], private: bool) -> dict[str, Any]:
    host = ssh.resolve(str(body.get("host") or ""))
    user, password, trust = (body.get(k) or "" for k in ("user", "password", "trust"))
    if user and not (isinstance(user, str) and USER.fullmatch(user)):
        raise ValueError("用户名格式不对")
    if (
        not isinstance(password, str)
        or len(password) > 256
        or re.search(r"[\r\n\0]", password)
    ):
        raise ValueError("密码格式不对")
    if trust and not (isinstance(trust, str) and FINGERPRINT.fullmatch(trust)):
        raise ValueError("主机指纹格式不对")
    if password and not private:
        raise ValueError(
            "当前网页没有加密，不能发送机器密码。请用 HTTPS，或在运行 VAP 的电脑上打开"
        )
    reply = signin.sign_in(host, user, password, trust, body.get("keep") is True)
    if reply.get("ok"):
        state.share_password(host)
    return reply


def forget(body: dict[str, Any]) -> dict[str, Any]:
    host = ssh.resolve(str(body.get("host") or ""))
    with settings.RUN_LOCK:
        busy = settings.RUN_STATE["running"] and settings.RUN_STATE["host"] == host
    if busy or machine_test.running_on(host):
        raise RuntimeError("这台机器正在跑实验或测试，结束后再移除")
    return {"message": signin.forget(host), "known": listing()}
