"""Device snapshots and explicit TCP samples for the current VAP deployment."""

import ipaddress
import json
import os
import queue
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vap.clock_probe.execution.host import ssh_command
from vap.remote import known, ssh
from vap.server import machines, settings

HEAD = socket.gethostname()
MAX_NODES = 32


def control_only():
    """Windows and WSL are control hosts only."""
    if sys.platform == "win32":
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def info():
    config = (
        settings.CONFIG_PATH
        if settings.CONFIG_PATH.is_file()
        else settings.DEFAULT_CONFIG_PATH
    )
    data = json.loads(config.read_text(encoding="utf8"))
    roots = [
        data["model_cfg"]["model_path"],
        *os.getenv("VAP_MODEL_ROOTS", "").split(os.pathsep),
    ]
    return {
        "head": HEAD,
        "machines": list(ssh.machines()),
        "known": machines.listing(),
        "control_only": control_only(),
        "roots": list(
            dict.fromkeys(r for r in roots if r and r.startswith("/") and r.strip("/"))
        ),
    }


def command(host, key):
    if host == HEAD:
        return [sys.executable, "-u", "-"]
    if not isinstance(host, str) or not re.fullmatch(
        r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,252}", host
    ):
        raise ValueError("Worker 需要有效主机名、IP 或 SSH 别名")
    args = ssh_command(host, ["python3", "-u", "-"], key)
    return [
        args[0],
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ForwardAgent=no",
        *args[1:],
    ]


def endpoints(body):
    nodes = body.get("nodes")
    workers = body.get("workers", [])
    if (
        not isinstance(nodes, list)
        or not 1 <= len(nodes) <= MAX_NODES
        or not isinstance(workers, list)
        or len(workers) >= MAX_NODES
        or not all(isinstance(n, str) and n for n in nodes + workers)
        or len(set(nodes)) != len(nodes)
        or HEAD in workers
        or any(n != HEAD and n not in workers for n in nodes)
    ):
        raise ValueError("请检查主节点与 Worker 列表，最多支持 32 台")
    key = body.get("key") or None
    if key is not None and (
        not isinstance(key, str) or not Path(key).expanduser().is_file()
    ):
        raise ValueError("SSH 密钥路径不可用")
    for node in nodes:
        command(node, key)
    return nodes, key


def discover(body):
    kind = body.get("kind")
    single = isinstance(body.get("nodes"), list) and len(body["nodes"]) == 1
    single = single and not body.get("workers")
    if single:
        nodes, key = [ssh.resolve(body["nodes"][0])], None
    else:
        nodes, key = endpoints(body)
    path = body.get("root", "")
    if kind not in ("gpu", "models"):
        raise ValueError("未知探测类型")
    if kind == "models" and (
        not isinstance(path, str)
        or not path.startswith("/")
        or not path.strip("/")
        or ".." in Path(path).parts
    ):
        raise ValueError("请填写有效的权重目录绝对路径")
    payload = {
        "kind": kind,
        "root": path if kind == "models" else "",
        "allowed": [path] if single and not ssh.is_local(nodes[0]) else info()["roots"],
    }
    if single:
        reply = query_machine(nodes[0], payload)
        if reply.get("gpus"):
            card = reply["gpus"][0]
            facts = {
                "card": card.get("name") or card.get("gfx"),
                "memory": card.get("total"),
            }
            facts |= {"cards": len(reply["gpus"]), "last": time.time()}
            known.save(nodes[0], **facts)
        return [reply]
    with ThreadPoolExecutor(max_workers=min(len(nodes), 6)) as pool:
        return list(pool.map(lambda host: query(host, key, payload), nodes))


def sample(body):
    nodes, key = endpoints(body)
    if len(nodes) != 2:
        raise ValueError("请选择两个不同节点")
    # The SSH peer is always the listener, bound to its SSH login address.
    if nodes[1] == HEAD:
        raise ValueError("主节点应排在第一位")
    return link_pair(*nodes, key)


def query_machine(host, payload):
    if payload["kind"] == "gpu" and host == ssh.short(HEAD) and control_only():
        return {"gpus": [], "error": "控制端不探测本机 GPU，请选择远端实验节点"}
    program = PROBE + "\nrun(json.loads(" + repr(json.dumps(payload)) + "))\n"
    try:
        reply = ssh.run(
            host,
            ["python3", "-"],
            data=program.encode(),
            timeout=20 if payload["kind"] == "gpu" else 60,
        )
        return json.loads(reply)
    except ConnectionError as e:
        return {"error": str(e), "sign_in": isinstance(e, ssh.SignInNeeded)}
    except (ssh.CommandFailed, ValueError):
        return {"error": "这台机器需要可用的 Python 3"}


def query(host, key, payload):
    program = PROBE + "\nrun(json.loads(" + repr(json.dumps(payload)) + "))\n"
    try:
        result = subprocess.run(
            command(host, key),
            input=program.encode(),
            capture_output=True,
            timeout=12 if payload["kind"] == "gpu" else 45,
        )
        if result.returncode:
            return {
                "error": (
                    "SSH 连接失败，请检查主机指纹、别名和密钥"
                    if result.returncode == 255
                    else "节点需要可用的 Python 3"
                )
            }
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return {"error": "检测超时，请检查连接或缩小权重目录范围"}
    except (ValueError, OSError):
        return {"error": "读取设备或目录失败"}


PROBE = r"""
import os, json, re, stat
from pathlib import Path

def read(path):
    try:
        return Path(path).read_text(errors='replace').strip()
    except OSError:
        return ''

def numa(path):
    # The node is written on the PCI device, some levels above a disk.
    for folder in [path]+list(path.parents)[:6]:
        value=read(folder/'numa_node')
        if value:
            return int(value) if value.isdigit() else None
    return None

def threads(cpulist):
    return sum(int(p.split('-')[-1])-int(p.split('-')[0])+1 for p in cpulist.split(',') if p)

def kibibytes(text, name):
    found=re.search(name+r':\s+([0-9]+) kB',text)
    return int(found.group(1))*1024 if found else None

def host():
    nodes=[]
    for folder in Path('/sys/devices/system/node').glob('node[0-9]*'):
        nodes.append(dict(id=int(folder.name[4:]), threads=threads(read(folder/'cpulist')),
                          memory=kibibytes(read(folder/'meminfo'),'MemTotal')))
    text=read('/proc/meminfo')
    if not nodes:
        nodes=[dict(id=0,threads=os.cpu_count(),memory=kibibytes(text,'MemTotal'))]
    disks=[]
    for folder in sorted(Path('/sys/block').glob('*')):
        size=read(folder/'size')
        if (folder/'device').exists() and size.isdigit() and int(size) and read(folder/'removable')!='1':
            disks.append(dict(name=folder.name, model=read(folder/'device/model'), size=int(size)*512,
                              numa=numa((folder/'device').resolve())))
    cpu=re.search(r'model name\s*:\s*(.*)',read('/proc/cpuinfo'))
    return dict(name=read('/sys/class/dmi/id/product_name'), cpu=cpu.group(1).strip() if cpu else '',
                nodes=sorted(nodes,key=lambda n:n['id']), disks=disks, available=kibibytes(text,'MemAvailable'))

def chips():
    # Compute units and GPU generation by render node number.
    found={}
    for node in Path('/sys/class/kfd/kfd/topology/nodes').glob('*'):
        values=dict(re.findall(r'^(\w+) ([0-9]+)$',read(node/'properties'),re.M))
        version,per=int(values.get('gfx_target_version',0)),int(values.get('simd_per_cu',0))
        if version and per:
            found['renderD'+values.get('drm_render_minor','')]=dict(
                gfx='gfx%d%x%x'%(version//10000,version//100%100,version%100), cu=int(values['simd_count'])//per,
                  ecc=bool(int(values.get('capability',0)) & 0x100000))
    return found

def product(dev):
    # Not every card is in this list.
    key='%s,%s,'%(read(dev/'device')[2:].upper(),read(dev/'revision')[2:].upper())
    for line in read('/usr/share/libdrm/amdgpu.ids').splitlines():
        if re.sub(r'\s','',line).startswith(key):
            return line.split(',',2)[2].strip()
    return ''

def devices():
    cards = []
    known = chips()
    for node in sorted(Path('/sys/class/drm').glob('renderD*')):
        if not re.fullmatch(r'renderD[0-9]+',node.name):
            continue
        dev=node/'device'
        def number(key):
            try:
                n=int((dev/key).read_text().strip())
                return n if n >= 0 else None
            except (OSError,ValueError):
                return None
        try:
            if (dev/'vendor').read_text().strip().lower()!='0x1002':
                continue
        except OSError:
            continue
        path='/dev/dri/'+node.name
        cards.append(dict(path=path, used=number('mem_info_vram_used'), total=number('mem_info_vram_total'),
                          util=number('gpu_busy_percent'), accessible=os.access(path,os.R_OK|os.W_OK),
                          pci=dev.resolve().name, numa=numa(dev.resolve()), name=product(dev),
                          **known.get(node.name,{})))
    return dict(gpus=cards, host=host())

def models(root, allowed):
    base=Path(root).resolve(strict=True)
    if not any(a==base or a in base.parents for a in (Path(x).resolve() for x in allowed)):
        raise ValueError("目录不在服务启动时指定的范围内")
    if not base.is_dir() or not os.access(str(base),os.R_OK|os.X_OK):
        raise ValueError("无法读取权重目录")
    found=[]
    skipped=[]
    def fail(e):
        if e.filename==str(base):
            raise ValueError("无法读取权重目录")
        skipped.append(1)
    for folder,dirs,files in os.walk(str(base),onerror=fail,followlinks=False):
        here=Path(folder)
        dirs[:]=[d for d in dirs if not d.startswith('.') and d not in ('__pycache__','node_modules')]
        if len(here.relative_to(base).parts)>=6:
            dirs.clear()
        if len(found)>=4096:
            raise ValueError('候选目录过多，请缩小扫描范围')
        if not any(f.lower().endswith(('.safetensors','.bin','.pt','.pth','.gguf')) and
                   f.lower() not in ('optimizer.pt','training_args.bin','scheduler.pt') for f in files):
            continue
        if here==base:
            name='.'
        else:
            name=here.relative_to(base).as_posix()
        entry=dict(name=name)
        conf=here/'config.json'
        try:
            # Do not open symlinks, devices or unusually large configs.
            st=conf.lstat()
            if stat.S_ISREG(st.st_mode) and st.st_size<=2097152:
                with conf.open('r',encoding='utf8') as fp:
                    meta=json.load(fp)
                meta=meta.get('text_config') or meta
                for k,key in [('heads','num_attention_heads'),('layers','num_hidden_layers'),('experts','num_experts')]:
                    n=meta.get(key)
                    if type(n) is int and n>0:
                        entry[k]=n
        except (ValueError,OSError,AttributeError):
            pass
        found.append(entry)
    return dict(models=sorted(found,key=lambda x:x['name'].lower()), skipped=len(skipped))

def run(req):
    try:
        result=devices() if req['kind']=='gpu' else models(req['root'],req['allowed'])
    except FileNotFoundError:
        result=dict(error="权重目录不存在")
    except PermissionError:
        result=dict(error="权重目录访问受限")
    except ValueError as exc:
        result=dict(error=str(exc))
    except OSError:
        result=dict(error="远端读取失败")
    print(json.dumps(result))
"""

LINK_CODE = r"""
import json, os, socket, time, statistics
from contextlib import closing
def readn(conn,size):
    while size:
        chunk=conn.recv(min(262144,size))
        if not chunk: raise EOFError()
        size-=len(chunk)
def send_block(conn):
    payload=b'v'*262144
    start=time.perf_counter()
    for _ in range(64): conn.sendall(payload)
    readn(conn,1)
    return (16*1024*1024*8)/((time.perf_counter()-start)*1e9)
def accept_block(conn):
    readn(conn,16*1024*1024)
    conn.sendall(b'K')
def wire(conn):
    conn.settimeout(8)
    conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
def receiver(token):
    ip=os.environ['SSH_CONNECTION'].split()[2]
    with socket.socket(socket.AF_INET6 if ':' in ip else socket.AF_INET,socket.SOCK_STREAM) as srv:
        srv.settimeout(12)
        srv.bind((ip,0))
        srv.listen(1)
        print(json.dumps([ip,srv.getsockname()[1]]),flush=True)
        conn,_=srv.accept()
        with closing(conn):
            wire(conn)
            received=b''
            while len(received)<len(token):
                piece=conn.recv(len(token)-len(received))
                if not piece: raise EOFError()
                received+=piece
            if received!=token: raise ValueError()
            for _ in range(8):
                readn(conn,1)
                conn.sendall(b'P')
            accept_block(conn)
            reverse=send_block(conn)
            print(json.dumps({'reverse':reverse}),flush=True)
def sender(token,addr):
    with socket.create_connection(addr,timeout=6) as conn:
        wire(conn)
        conn.sendall(token)
        measures=[]
        for _ in range(8):
            start=time.perf_counter()
            conn.sendall(b'P')
            readn(conn,1)
            measures.append(1000*(time.perf_counter()-start))
        forward=send_block(conn)
        accept_block(conn)
        print(json.dumps({'forward':forward,'rtt':statistics.median(measures[1:])}),flush=True)
"""
test_lock = threading.Lock()


def _launch(host, code, key):
    proc = subprocess.Popen(
        command(host, key),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        proc.stdin.write((LINK_CODE + "\n" + code + "\n").encode("utf8"))
        proc.stdin.close()
        proc.stdin = None
        return proc
    except BaseException:
        proc.kill()
        proc.wait()
        raise


def link_pair(a, b, key):
    if not test_lock.acquire(blocking=False):
        return dict(error="另一组测速正在进行，请稍后再试")
    processes = []
    try:
        nonce = secrets.token_hex(24).encode("ascii")
        server = _launch(b, "receiver(" + repr(nonce) + ")", key)
        processes.append(server)
        ready = queue.Queue()
        threading.Thread(
            target=lambda: ready.put(server.stdout.readline(512)), daemon=True
        ).start()
        data = json.loads(ready.get(timeout=9))
        address = str(ipaddress.ip_address(data[0]))
        port = int(data[1])
        if not 1024 <= port <= 65535:
            raise ValueError()
        client = _launch(
            a, "sender(" + repr(nonce) + "," + repr((address, port)) + ")", key
        )
        processes.append(client)
        reply = client.communicate(timeout=30)[0]
        back = server.communicate(timeout=6)[0]
        if client.returncode or server.returncode:
            return dict(
                error="直连失败，请确认节点间 SSH 登录地址可达，且允许临时 TCP 端口"
            )
        fwd = json.loads(reply)
        rev = json.loads(back)
        result = dict(forward=fwd["forward"], reverse=rev["reverse"], rtt=fwd["rtt"])
        if not all(type(v) in (int, float) and 0 <= v < 1e8 for v in result.values()):
            raise ValueError()
        return result
    except (queue.Empty, subprocess.TimeoutExpired):
        return dict(error="测速超时，请检查节点间地址和端口")
    except (ValueError, TypeError, OSError, IndexError, KeyError):
        return dict(error="测速未完成，请检查 SSH 权限、Python 3 与节点地址")
    finally:
        for p in processes:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdout.close()
        test_lock.release()
