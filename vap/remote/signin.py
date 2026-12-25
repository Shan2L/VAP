"""Sign in to a machine with a user name and password, or remove it again."""

from __future__ import annotations

import re
import shlex
import socket
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from vap.remote import known, ssh

SECONDS = 45
ADD = """
umask 077
mkdir -p ~/.ssh && touch ~/.ssh/authorized_keys || exit 1
f=~/.ssh/authorized_keys
grep -qxF {key} "$f" && exit 0
if [ -s "$f" ] && [ -n "$(tail -c 1 "$f")" ]; then echo >> "$f"; fi
echo {key} >> "$f"
"""
REMOVE = """
umask 077
f=$(readlink -f ~/.ssh/authorized_keys) && [ -f "$f" ] || exit 0
grep -vxF {key} "$f" > "$f.vap"
if [ $? -le 1 ]; then mv "$f.vap" "$f"; else rm -f "$f.vap"; exit 1; fi
"""


def _public_key() -> str:
    public = ssh.KEY.with_suffix(".pub")
    if not public.is_file():
        ssh.KEY.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        ssh.execute(
            [
                ssh.program("ssh-keygen"),
                *("-q", "-t", "ed25519", "-N", "", "-C"),
                f"vap@{socket.gethostname()}",
                *("-f", str(ssh.KEY)),
            ]
        ).check_returncode()
    return public.read_text(encoding="ascii").strip()


def _script(text: str) -> bytes:
    return text.format(key=shlex.quote(_public_key())).encode()


def _attempt(
    alias: str, login: ssh.Login, trust: str = "", data: bytes | None = None
) -> tuple[str, str]:
    """Return what came of it: ok, trust, denied, changed or down, with ssh's words."""
    with TemporaryDirectory() as folder:
        note = Path(folder) / "question"
        try:
            done = ssh.execute(
                ssh.command(alias, "sh -s" if data else "true", login, ask=True),
                env=ssh.environment(alias, login, trust=trust, note=str(note)),
                data=data,
                timeout=SECONDS,
            )
        except subprocess.TimeoutExpired:
            return "down", ""
        question = note.read_text(encoding="utf-8") if note.is_file() else ""
    detail = done.stderr.decode("utf-8", "replace")
    if done.returncode == 0:
        return "ok", ""
    if question:
        return "trust", question
    if "identification has changed" in detail.lower():
        return "changed", detail
    return ("denied" if "permission denied" in detail.lower() else "down"), detail


def _question(host: str, question: str) -> dict:
    found = re.search(r"(SHA256:[A-Za-z0-9+/=]+)", question)
    named = re.search(r"host '([^']+)'", question)
    if not found:
        raise RuntimeError(ssh.reason(host, "host key"))
    return {"trust": found[1], "address": named[1] if named else host}


def _refusal(host: str, target: str, detail: str) -> str | None:
    """Why a password cannot help, if ssh's words say so."""
    for who, methods in re.findall(r"(\S+@\S+): Permission denied \(([^)]*)\)", detail):
        if who.lower() != target.lower():
            return f"要先经过 {who}，那台还没有免密登录，请先给它设置 SSH 密钥"
        if "password" not in methods and "keyboard-interactive" not in methods:
            return f"{host} 不接受密码登录，只能用 SSH 密钥"
    return None


def _install_key(alias: str, login: ssh.Login) -> bool:
    if _attempt(alias, login, data=_script(ADD))[0] != "ok":
        return False
    if _attempt(alias, ssh.Login(login.user, None, True))[0] == "ok":
        return True
    _attempt(alias, login, data=_script(REMOVE))
    return False


def sign_in(host: str, user: str, password: str, trust: str, keep: bool) -> dict:
    saved = ssh.saved_login(host)
    login = ssh.Login(user or saved.user, None, saved.key)
    kind = detail = alias = ""
    for alias in ssh.routes(host):
        kind, detail = _attempt(alias, login, trust)
        if kind != "down":
            break
    if kind == "denied":
        target = ssh.target(alias, login.user)
        refusal = _refusal(host, target, detail)
        if refusal:
            raise RuntimeError(refusal)
        name = login.user or target.partition("@")[0]
        if not password:
            return {"password": True, "user": name}
        login = ssh.Login(login.user, password)
        kind, detail = _attempt(alias, login, trust)
        if kind == "denied":
            return {"password": True, "user": name, "message": "用户名或密码不对"}
    if kind == "trust":
        return _question(host, detail)
    if kind != "ok":
        raise RuntimeError(ssh.reason(host, detail))
    ssh.working[host] = alias
    message = ""
    ssh.passwords.pop(host, None)
    if login.secret:
        installed = keep and _install_key(alias, login)
        login = login._replace(key=installed)
        if not installed:
            ssh.passwords[host] = password
            if keep:
                message = "这台机器没有接受密钥，VAP 重启后需要重新输入密码"
    known.save(host, user=login.user, key=login.key, password=host in ssh.passwords)
    return {"ok": True, "message": message}


def forget(host: str) -> str:
    """Drop a machine, and the key that VAP added to it."""
    left = ""
    if ssh.saved_login(host).key:
        try:
            ssh.run(host, "sh -s", data=_script(REMOVE), timeout=SECONDS)
        except (ConnectionError, RuntimeError):
            left = f"{host} 现在连不上，它的 authorized_keys 里还留着 VAP 的公钥"
    known.forget(host)
    ssh.passwords.pop(host, None)
    ssh.working.pop(host, None)
    return left
