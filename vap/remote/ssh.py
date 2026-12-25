"""SSH access from the controller, on Windows or Linux."""

from __future__ import annotations

import ipaddress
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from vap.remote import askpass, known
from vap.runtime_paths import VAP_HOME

NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,252}")
REASONS = (
    (
        "identification has changed",
        "的主机指纹和上次不一样。可能重装过系统，也可能连到了别的机器，请先核对",
    ),
    ("permission denied", "没有免密登录，需要用户名和密码"),
    ("host key", "是第一次连接，需要先确认主机指纹"),
    ("could not resolve", "找不到，请检查机器名"),
    ("no such host", "找不到，请检查机器名"),
)
KEY = VAP_HOME / "ssh" / "id_ed25519"
working: dict[str, str] = {}
# Kept in memory only; a machine that takes the key needs none.
passwords: dict[str, str] = {}


class Login(NamedTuple):
    user: str | None = None
    secret: str | None = None
    key: bool = False


class Unreachable(ConnectionError):
    """The machine could not be reached; whatever runs there is unaffected."""


class SignInNeeded(Unreachable):
    pass


class CommandFailed(RuntimeError):
    pass


def ssh_text() -> str:
    path = Path.home() / ".ssh" / "config"
    return path.read_text(encoding="utf-8-sig") if path.is_file() else ""


def short(name: str) -> str:
    return name.strip().lower().rstrip(".").removesuffix(".amd.com")


def is_local(host: str) -> bool:
    return os.name == "posix" and host == short(socket.gethostname())


def machines() -> dict[str, list[str]]:
    """Map each machine in ~/.ssh/config to its aliases, one per Host block."""
    blocks: list[list] = []
    for line in ssh_text().splitlines():
        words = re.split(r"[\s=]+", line.strip(), maxsplit=1)
        if len(words) < 2:
            continue
        key, value = words[0].lower(), words[1].strip().strip('"')
        if key in ("host", "match"):
            names = value.split() if key == "host" else []
            blocks.append([[n for n in names if NAME.fullmatch(n)], ""])
        elif key == "hostname" and blocks and not blocks[-1][1]:
            blocks[-1][1] = value
    found: dict[str, list[str]] = {}
    for aliases, address in blocks:
        if not aliases:
            continue
        name = address or aliases[0]
        try:
            ipaddress.ip_address(name)
            name = aliases[0]
        except ValueError:
            pass
        found.setdefault(short(name), []).append(aliases[0])
    if Path("/dev/kfd").exists():
        local = short(socket.gethostname())
        found.setdefault(local, [local])
    return dict(sorted(found.items(), key=lambda item: _natural(item[0])))


def _natural(name: str) -> list:
    return [
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in re.split(r"(\d+)", name)
        if part
    ]


def resolve(name: str) -> str:
    """Return the machine name for a host name or alias, known or not."""
    text = short(str(name))
    if not NAME.fullmatch(text):
        raise ValueError("请输入有效的机器名或 SSH 别名")
    for target, aliases in machines().items():
        if text == target or text in [alias.lower() for alias in aliases]:
            return target
    return text


def program(name: str) -> str:
    if os.name == "nt":
        path = Path(os.environ["SystemRoot"]) / f"System32/OpenSSH/{name}.exe"
        if path.is_file():
            return str(path)
    return shutil.which(name) or name


def saved_login(host: str) -> Login:
    record = known.load().get(host, {})
    return Login(record.get("user"), passwords.get(host), bool(record.get("key")))


@lru_cache(maxsize=256)
def target(alias: str, user: str | None) -> str:
    """user@address, as ssh names the machine when it asks for a password."""
    args = [program("ssh"), "-G", *(["-l", user] if user else []), "--", alias]
    lines = execute(args).stdout.decode("utf-8", "replace").splitlines()
    facts = dict(line.split(" ", 1) for line in lines if " " in line)
    return f"{facts.get('user', '')}@{facts.get('hostname', alias)}"


def environment(
    alias: str, login: Login, *, trust: str = "", note: str = ""
) -> dict[str, str]:
    # A windowless Windows parent may hold a second, shorter PATH.
    env = dict(os.environ)
    if login.secret or note:
        helper = "vap-askpass.exe" if os.name == "nt" else "vap-askpass"
        env |= {
            "SSH_ASKPASS": str(Path(sys.executable).with_name(helper)),
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": env.get("DISPLAY") or ":0",
            askpass.TARGET: target(alias, login.user),
            askpass.SECRET: login.secret or "",
            askpass.TRUST: trust,
            askpass.NOTE: note,
        }
    return env


def command(
    alias: str, remote: str, login: Login = Login(), *, ask: bool = False
) -> list[str]:
    args = [program("ssh"), "-T"]
    if login.user:
        args += ["-l", login.user]
    if login.key:
        args += ["-o", f'IdentityFile="{KEY.as_posix()}"']
    if not login.secret:
        args += ["-o", "PreferredAuthentications=gssapi-with-mic,hostbased,publickey"]
    for option in (
        "BatchMode=no" if login.secret or ask else "BatchMode=yes",
        "NumberOfPasswordPrompts=1",
        "StrictHostKeyChecking=ask" if ask else "StrictHostKeyChecking=yes",
        "ClearAllForwardings=yes",
        "ForwardAgent=no",
        "ConnectTimeout=10",
        "ServerAliveInterval=15",
        "ServerAliveCountMax=4",
    ):
        args += ["-o", option]
    return [*args, "--", alias, remote]


def reason(host: str, detail: str) -> str:
    for text, message in REASONS:
        if text in detail.lower():
            return f"{host} {message}"
    return f"{host} 连接不上，请检查网络或 SSH 配置"


def routes(host: str) -> list[str]:
    """The aliases of a machine, the one that worked last first."""
    aliases = [host] if is_local(host) else machines().get(host, [host])
    if host in working:
        aliases = list(dict.fromkeys([working[host], *aliases]))
    return aliases


def run(
    host: str,
    args: list[str] | str,
    *,
    data: bytes | None = None,
    output: Path | None = None,
    timeout: float = 60,
) -> bytes:
    """Run one command on a machine, trying its aliases until one connects."""
    remote = args if isinstance(args, str) else shlex.join(args)
    failure = refusal = ""
    for alias in routes(host):
        try:
            done = _once(alias, remote, data, output, timeout)
        except subprocess.TimeoutExpired:
            failure = failure or f"{host} 没有及时响应"
            continue
        # 255 is ssh's own failure; the remote command did not report anything.
        if done.returncode == 255:
            detail = done.stderr.decode("utf-8", "replace")
            message = reason(host, detail)
            failure = failure or message
            if any(message.endswith(text) for _, text in REASONS[1:3]):
                refusal = refusal or message
            continue
        working[host] = alias
        if done.returncode:
            detail = done.stderr.decode("utf-8", "replace").strip()
            raise CommandFailed(detail[-2000:] or f"exit code {done.returncode}")
        return done.stdout or b""
    if refusal:
        # Repeating a wrong password could lock the account.
        passwords.pop(host, None)
        raise SignInNeeded(refusal)
    raise Unreachable(failure)


def _once(alias, remote, data, output, timeout):
    if is_local(alias):
        args, env = ["sh", "-c", remote], None
    else:
        login = saved_login(resolve(alias))
        args, env = command(alias, remote, login), environment(alias, login)
    return execute(args, env=env, data=data, output=output, timeout=timeout)


def execute(args, *, env=None, data=None, output=None, timeout=60):
    options = {
        "input": data,
        "stderr": subprocess.PIPE,
        "timeout": timeout,
        "env": env,
    }
    if data is None:
        options["stdin"] = subprocess.DEVNULL
        del options["input"]
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    if output is None:
        return subprocess.run(args, stdout=subprocess.PIPE, **options)
    with output.open("wb") as sink:
        return subprocess.run(args, stdout=sink, **options)
