"""Optional browser launch on a private loopback listener.

The trusted launcher requests a one-use ticket. Only the browser receives the
session cookie. The URL fragment stays out of HTTP requests and server logs.
"""

import os
import re
import secrets
import threading
import time
from http import HTTPStatus

from vap.server import settings

_LOCK = threading.Lock()
_PENDING: dict[str, float] = {}
TTL = 60


def local(handler):
    return (
        re.fullmatch(r"[A-Za-z0-9._-]{1,48}", os.getenv("VAP_BROWSER_LAUNCH", ""))
        and settings.SERVER_BIND_HOST == "127.0.0.1"
        and handler.client_address[0] == "127.0.0.1"
        and handler.headers.get("Host") == f"127.0.0.1:{handler.server.server_port}"
    )


def issue():
    with _LOCK:
        now = time.monotonic()
        for key in list(_PENDING):
            if _PENDING[key] <= now:
                del _PENDING[key]
        if len(_PENDING) >= 32:
            raise ValueError("Too many pending launches")
        ticket = secrets.token_urlsafe(32)
        _PENDING[ticket] = now + TTL
        return ticket


def consume(ticket):
    if not isinstance(ticket, str) or len(ticket) != 43:
        return False
    with _LOCK:
        deadline = _PENDING.pop(ticket, None)
        return deadline is not None and deadline > time.monotonic()


def post(handler, parsed):
    if (
        not local(handler)
        or handler.headers.get("Content-Type", "").split(";")[0] != "application/json"
    ):
        handler.send_error(HTTPStatus.FORBIDDEN)
        return
    try:
        if parsed.path == "/api/launch/new":
            if not handler.headers.get("X-VAP-Token") or not handler.is_authenticated(
                parsed
            ):
                handler.send_error(HTTPStatus.UNAUTHORIZED)
                return
            handler.read_json_body()
            handler.send_json({"ticket": issue()})
            return
        if handler.headers.get("Origin") != "http://" + handler.headers["Host"]:
            handler.send_error(HTTPStatus.FORBIDDEN)
            return
        if not consume(handler.read_json_body().get("ticket")):
            handler.send_json({"ready": False}, HTTPStatus.UNAUTHORIZED)
            return
        handler._issue_auth_cookie = True
        handler.send_json({"ready": True})
    except ValueError as exc:
        handler.send_json({"message": str(exc)}, HTTPStatus.BAD_REQUEST)


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VAP · 工作区</title>
<style>body{margin:0;min-height:100vh;display:grid;place-items:center;color:#ebf6ff;font:14px/1.8 system-ui;background:#091321}main{width:min(78vw,420px);background:#101c2b;border:1px solid #2e465b;border-radius:16px;padding:32px}h1{font-size:22px;margin:12px 0}strong{color:#72e2d1;letter-spacing:2px}p{color:#b0c4da}b{color:white}</style>
<main><strong>VAP　/　WORKSPACE</strong><h1>打开工作区</h1>
<p>__CONTROL__请双击 <b>__COMMAND__</b> 打开本地控制台。</p></main>
<script>
(async()=>{
 if(location.pathname!=="/open")return;
 const ticket=location.hash.slice(1);
 history.replaceState(null,"","/open");
 const heading=document.querySelector("h1");
 const hint=document.querySelector("p");
 heading.textContent="正在连接工作区…";
 hint.hidden=true;
 try{
  const res=await fetch("/api/launch/exchange",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({ticket})});
  if(res.ok && (await res.json()).ready){location.replace("/");return}
 }catch{}
 heading.textContent="连接已失效，请重新打开";
 hint.hidden=false;
})();
</script></html>"""


def page(handler):
    command = os.environ["VAP_BROWSER_LAUNCH"]
    profile = {
        "Open-CSE8.cmd": "cse8",
        "Open-CSE17.cmd": "cse17",
        "Open-VAP.cmd": "wsl",
    }.get(command)
    control = (
        f'<a style="color:#73e6ce" href="http://localhost:18990/?target={profile}">使用固定口令连接 →</a><br>若控制台未启动，'
        if profile
        else ""
    )
    content = (
        PAGE.replace("__COMMAND__", command).replace("__CONTROL__", control).encode()
    )
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(content)))
    handler.send_header("X-Frame-Options", "DENY")
    handler.send_header("Referrer-Policy", "no-referrer")
    handler.send_header(
        "Content-Security-Policy",
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
    )
    handler.end_headers()
    handler.wfile.write(content)
