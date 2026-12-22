"""Optional device pairing for a loopback-only desktop installation."""

import os
import secrets
import threading
import time
from http import HTTPStatus

from vap.server import settings

_LOCK = threading.Lock()
_PENDING = {}


def local(handler):
    return (
        os.getenv("VAP_LOCAL_PAIRING") == "1"
        and settings.SERVER_BIND_HOST == "127.0.0.1"
        and handler.client_address[0] == "127.0.0.1"
        and handler.headers.get("Host") == f"127.0.0.1:{handler.server.server_port}"
    )


def step(op, body):
    with _LOCK:
        now = time.monotonic()
        for key in list(_PENDING):
            if _PENDING[key][0] <= now:
                del _PENDING[key]
        if op == "begin":
            if len(_PENDING) >= 32:
                raise ValueError("请求过多，稍后刷新。")
            code = secrets.token_hex(5).upper()
            while code in _PENDING:
                code = secrets.token_hex(5).upper()
            nonce = secrets.token_urlsafe(32)
            _PENDING[code] = (now + 120, nonce, False)
            return dict(code=code, nonce=nonce)
        code = body.get("code")
        if not isinstance(code, str) or code not in _PENDING:
            raise ValueError("配对请求不存在或已过期，请刷新。")
        expires, nonce, approved = _PENDING[code]
        if op == "approve":
            _PENDING[code] = (expires, nonce, True)
            return {"accepted": True}
        provided = body.get("nonce")
        if (
            op != "finish"
            or not isinstance(provided, str)
            or not provided.isascii()
            or not secrets.compare_digest(provided, nonce)
        ):
            raise ValueError("配对请求无效。")
        if approved:
            del _PENDING[code]
        return {"ready": approved}


def post(handler, parsed):
    op = parsed.path.split("/")[-1]
    if (
        not local(handler)
        or handler.headers.get("Content-Type", "").split(";")[0] != "application/json"
    ):
        handler.send_error(HTTPStatus.FORBIDDEN)
        return
    if op == "approve":
        if not handler.require_authorized(
            parsed, require_same_origin=True, require_json=True
        ):
            return
    elif handler.headers.get("Origin") != "http://" + handler.headers["Host"]:
        handler.send_error(HTTPStatus.FORBIDDEN)
        return
    try:
        data = step(op, handler.read_json_body())
        if op == "finish" and data["ready"]:
            handler._issue_auth_cookie = True
        handler.send_json(data)
    except ValueError as exc:
        handler.send_json(dict(message=str(exc)), HTTPStatus.BAD_REQUEST)


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VAP · 本机连接</title>
<style>*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;color:#ebf6ff;font:14px/1.75 system-ui;background:radial-gradient(ellipse at 34% 12%,#18334a,#080e18 65%)}main{width:min(90vw,460px);background:#101c2b;border:1px solid #2e465b;box-shadow:0 24px 72px #0005;border-radius:18px;padding:32px}h1{font-size:23px;margin:12px 0}strong{color:#72e2d1;letter-spacing:2px}p{color:#b0c4da}b{color:white}output{display:block;background:#08111c;color:#70ecda;font:600 24px monospace;letter-spacing:3px;text-align:center;border-radius:8px;padding:15px}small{display:block;margin-top:14px;color:#9eb3c9}</style>
<main><strong>VAP　/　LOCAL</strong><h1>连接本机工作区</h1>
<p>双击 <b>Open-VAP.cmd</b> 在默认浏览器打开。要在当前浏览器继续，请在本机 VAP-App 文件夹双击 <b>Pair-VAP.cmd</b>，输入下方配对码。</p>
<output id="code">正在连接…</output><small id="hint">两分钟内有效。仅确认自己打开的页面。</small></main>
<script>
async function send(op,body){
 const res=await fetch('/api/pair/'+op,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const result=await res.json();
 if(!res.ok)throw Error(result.message);
 return result;
}
async function init(){
 const ticket=await send('begin',{});
 document.querySelector('output').textContent=ticket.code;
 for(let i=0;i<82;i++){
  await new Promise(done=>setTimeout(done,1500));
  if((await send('finish',ticket)).ready){location.reload();return}
 }
 throw Error('请求已过期，请刷新。');
}
init().catch(e=>{document.querySelector('output').textContent='连接已失效';document.querySelector('small').textContent=e.message});
</script></html>""".encode()


def page(handler):
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(PAGE)))
    handler.send_header("X-Frame-Options", "DENY")
    handler.send_header("Referrer-Policy", "no-referrer")
    handler.send_header(
        "Content-Security-Policy",
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
    )
    handler.end_headers()
    handler.wfile.write(PAGE)
