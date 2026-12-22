"""Single-user Windows coordinator. All execution stays with the Linux VAP API."""

from __future__ import annotations

import copy
import http.client
import json
import math
import secrets
import threading
import time
from pathlib import Path

HEADS = {"cse8": "cse-ai-8", "cse17": "cse-ai-17", "wsl": "Ubuntu"}
FIELDS = {
    "concurrency": "--max-concurrency",
    "requests": "--num-prompts",
    "input": "--random-input-len",
    "output": "--random-output-len",
}
LIMIT = 32 * 1024**2


class Problem(Exception):
    pass


def require(ok, message):
    if not ok:
        raise Problem(message)


class Node:
    def __init__(self, target, port, address):
        self.port = port
        self.cookie = ""
        prefix = f"http://127.0.0.1:{port}/open#"
        require(address.startswith(prefix), "节点入口与端口不一致")
        result = self.call("launch/exchange", {"ticket": address[len(prefix) :]})
        require(self.cookie and result.get("ready"), "节点登录已过期")
        self.name = self.call("fabric")["head"]
        require(
            target == "wsl" or self.name.lower().split(".")[0] == HEADS[target],
            "节点身份不匹配",
        )

    def call(self, route, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=95)
        try:
            headers = {
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{self.port}",
            }
            if self.cookie:
                headers["Cookie"] = self.cookie
            conn.request(
                "GET" if body is None else "POST",
                "/api/" + route,
                None if body is None else json.dumps(body).encode(),
                headers,
            )
            response = conn.getresponse()
            require(
                response.status == 200,
                f"节点 {route} 返回 {response.status}，请检查 Linux 控制台或重新连接",
            )
            if route == "launch/exchange":
                self.cookie = response.getheader("Set-Cookie", "").split(";")[0]
            data = response.read(LIMIT + 1)
            require(len(data) <= LIMIT, "节点响应超过 32 MiB")
            return json.loads(data)
        finally:
            conn.close()

    def discover(self, kind, root=""):
        data = self.call(
            "fabric/discover",
            {
                "nodes": [self.name],
                "workers": [],
                "key": None,
                "kind": kind,
                "root": root,
            },
        )[0]
        require(not data.get("error"), "节点设备或模型目录读取失败")
        return data["gpus" if kind == "gpu" else "models"]


def free(card):
    return bool(
        card.get("accessible")
        and card.get("total")
        and card.get("used") is not None
        and 0 <= card["used"] <= 2**30
    )


def snapshot(node):
    c = node.call("config")["config"]
    bench = c["vllm_bench_cfg"]
    model = c["model_cfg"]
    image = c["container_cfg"]
    listing = node.call("library")
    cards = node.discover("gpu")
    for g in cards:
        g["free"] = free(g)
    try:
        models = node.discover("models", model["model_path"])
    except Problem:
        models = []
    return c, dict(
        head=node.name,
        model=model["model_name"],
        root=model["model_path"],
        image=image["image_name"] + ":" + image["image_tag"],
        cards=cards,
        models=models,
        busy=node.call("run/status")["running"],
        reports=listing["reports"],
        runs=[
            {
                k: r.get(k)
                for k in (
                    "run_dir",
                    "model",
                    "parallel",
                    "timed",
                    "rank_traces",
                    "updated",
                )
            }
            for r in listing["runs"]
        ],
        **{k: bench.get(v) for k, v in FIELDS.items()},
    )


def plan(config, info, p):
    require(not info["busy"], "节点正在运行实验，请稍后刷新")
    d = config["vllm_deploy_cfg"]
    require(
        not (config.get("distributed_cfg") or {}).get("enable")
        and all(
            str(d.get(k, 1)) == "1"
            for k in ("-pp", "-dp", "--pipeline-parallel-size", "--data-parallel-size")
        )
        and not any(k in d for k in ("-ep", "--enable-expert-parallel")),
        "批次仅支持单机纯 TP 模板，请在节点工作区调整",
    )
    bench = config["vllm_bench_cfg"]
    require(
        bench.get("--dataset-name") == "random"
        and "--profile" not in bench
        and float(bench.get("--random-range-ratio", 0)) == 0,
        "仅支持固定长度 random 计时模板",
    )
    model = next((m for m in info["models"] if m["name"] == p["model"]), None)
    require(model and model.get("heads"), "模型未找到或缺少 attention heads")
    cards = p["cards"]
    avail = {g["path"] for g in info["cards"] if g["free"]}
    require(
        isinstance(cards, list)
        and cards
        and len(set(cards)) == len(cards)
        and set(cards) <= avail,
        "请选择空闲且可访问的设备",
    )
    tps = p["tp"]
    require(
        isinstance(tps, list)
        and tps
        and all(
            type(t) is int and 1 <= t <= len(cards) and model["heads"] % t == 0
            for t in tps
        )
        and len(tps) == len(set(tps)),
        "TP 必须整除注意力头数并匹配所选设备",
    )
    require(
        all(type(p[k]) is int and 1 <= p[k] <= 1000000 for k in FIELDS)
        and p["concurrency"] <= p["requests"],
        "请填写正整数，请求数不能低于并发",
    )
    n = p["rounds"]
    require(
        type(n) is int and 2 <= n <= 10 and n * len(tps) <= 50,
        "每档 2–10 轮，批次最多 50 次",
    )
    goal = p["goal"]
    require(
        all(
            type(goal[k]) in (int, float) and math.isfinite(goal[k]) and goal[k] >= 0
            for k in ("ttft_s", "tpot_ms", "attainment")
        )
        and 0 < goal["attainment"] <= 1,
        "请设置有效的服务目标",
    )
    order = sorted(tps)
    return [
        {"tp": tp, "repeat": str(i + 1), "status": "等待"}
        for i in range(n)
        for tp in (order[::-1] if i % 2 else order)
    ]


def build_config(template, p, job, name):
    c = copy.deepcopy(template)
    c["run_name"] = name
    c["model_cfg"]["model_name"] = p["model"]
    c["container_cfg"]["devices"] = p["cards"][: job["tp"]]
    d = c["vllm_deploy_cfg"]
    d.pop("--tensor-parallel-size", None)
    d["-tp"] = job["tp"]
    c["vllm_bench_cfg"].update({k: p[f] for f, k in FIELDS.items()})
    c["profiler_cfg"]["enable"] = False
    return c


def preflight(node, c):
    require(not node.call("run/status")["running"], "节点已有任务，停止下发")
    avail = {g["path"] for g in node.discover("gpu") if free(g)}
    require(
        set(c["container_cfg"]["devices"]) <= avail, "所选 GPU 状态已变化，请重新检测"
    )
    for route in ("validate", "check-ports", "check-resources"):
        r = node.call(route, c)
        require(
            r.get("valid") is True
            and all(x.get("ok") for x in r.get("checks", []))
            and all(
                x.get("available") or not x.get("blocking") for x in r.get("ports", [])
            ),
            f"{route} 未通过，请到节点工作区复核配置、镜像和端口",
        )


def frozen_reference(node, job, first):
    """Freeze an explicitly hypothetical curve before any larger layout is run."""
    setting = job["params"]["scenario"]
    data = node.call(
        "library/scaling",
        {
            "hardware": node.name,
            "runs": [dict(run=first["run"], repeat=first["repeat"])],
        },
    )
    rows = data["groups"][0]["configurations"]
    require(
        len(rows) == 1
        and rows[0]["tp"] == first["tp"]
        and len(rows[0]["runs"]) == 1
        and rows[0]["runs"][0]["id"] == first["run"],
        "校准轮身份不匹配",
    )
    base = rows[0]
    x = base.get("ttft_p95_s")
    y = base.get("per_gpu")
    if not x or not y or not all(math.isfinite(v) and v > 0 for v in (x, y)):
        return None
    points = []
    for t in sorted(job["params"]["tp"]):
        k = t / first["tp"]
        f = setting["fixed"] / 100
        s = setting["serial"] / 100
        points.append(dict(tp=t, x=x * (s + (1 - s) / k), y=y / (f * k + 1 - f)))
    return dict(
        method="Amdahl sensitivity v1",
        run=first["run"],
        created=time.time(),
        anchor=first["tp"],
        points=points,
        **setting,
    )


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    tmp.replace(path)


class Coordinator:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=True, parents=True)
        self.lock = threading.RLock()
        self.active = None
        self.cancel = threading.Event()
        self.nodes = {}
        self.pending = {}
        self.catalog = {}
        for f in self.folder.glob("*.json"):
            if f.name.endswith(".report.json"):
                continue
            try:
                item = json.loads(f.read_text(encoding="utf8"))
                if item["status"] in ("执行中", "停排中"):
                    item.update(
                        status="已中断",
                        message="主控重启，请在节点核对原任务，未自动重发",
                    )
                    save(f, item)
                self.catalog[item["id"]] = item
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def history(self):
        with self.lock:
            return copy.deepcopy(
                sorted(self.catalog.values(), key=lambda j: j["created"], reverse=True)
            )

    def connect(self, target, node):
        config, info = snapshot(node)
        with self.lock:
            self.nodes[target] = (node, config, info)
        return info

    def preview(self, target, payload):
        node, c, info = self.nodes[target]
        tasks = plan(c, info, payload)
        p = {k: payload[k] for k in (*FIELDS, "model", "tp", "cards", "rounds", "goal")}
        scenario = payload.get("scenario")
        if scenario is not None:
            require(
                all(
                    type(scenario[k]) in (int, float) and 0 <= scenario[k] <= 100
                    for k in ("fixed", "serial")
                ),
                "请将推演比例设为 0–100%",
            )
            p["scenario"] = {k: scenario[k] for k in ("fixed", "serial")}
        identifier = secrets.token_hex(6)
        job = dict(
            id=identifier,
            target=target,
            head=node.name,
            created=time.time(),
            image=info["image"],
            params=p,
            tasks=tasks,
            status="待确认",
            message="",
        )
        with self.lock:
            self.pending[target] = (job, node, c, time.monotonic())
        return job

    def start(self, target, identifier):
        with self.lock:
            require(not self.active, "已有批次正在执行")
            entry = self.pending.get(target)
            require(
                entry
                and entry[0]["id"] == identifier
                and time.monotonic() - entry[3] < 300,
                "计划已过期，请重新校验",
            )
            job, node, c, _ = entry
            require(self.nodes[target][0] is node, "节点已重连，请重新校验")
            self.pending.pop(target)
            self.cancel.clear()
            job["status"] = "执行中"
            save(self.folder / (identifier + ".json"), job)
            self.active = identifier
            self.catalog[identifier] = job
            threading.Thread(
                target=self.execute, args=(job, node, c), daemon=True
            ).start()

    def halt(self, identifier):
        with self.lock:
            require(identifier and self.active == identifier, "批次已结束")
            self.cancel.set()
            self.catalog[identifier]["status"] = "停排中"

    def execute(self, job, node, c, delay=4):
        path = self.folder / (job["id"] + ".json")
        current = None

        def update(obj, **fields):
            with self.lock:
                obj.update(fields)
                save(path, job)

        try:
            for i, task in enumerate(job["tasks"]):
                if self.cancel.is_set():
                    break
                current = task
                update(task, status="预检")
                tag = f"vap_{job['id']}_t{task['tp']}_r{task['repeat']}"
                config = build_config(c, job["params"], task, tag)
                preflight(node, config)
                with self.lock:
                    if self.cancel.is_set():
                        update(task, status="未下发")
                        break
                    update(task, status="下发中")
                state = node.call("run", config)
                run = state.get("run_dir")
                require(run and run.endswith(tag), "未收到匹配的 Run ID，请核对节点")
                update(task, status="运行中", run=run.split("/")[-1])
                while state["running"]:
                    time.sleep(delay)
                    state = node.call("run/status")
                    require(state.get("run_dir") == run, "运行身份已变化，停止下发")
                require(
                    state["exit_code"] == 0 and not state.get("stop_requested"),
                    "计时未正常结束，请查看节点控制台",
                )
                update(task, status="完成")
                current = None
                if (
                    i == 0
                    and not self.cancel.is_set()
                    and job["params"].get("scenario")
                    and len(job["params"]["tp"]) > 1
                ):
                    update(job, reference=frozen_reference(node, job, task))
            if any(t["status"] != "完成" for t in job["tasks"]):
                update(job, status="已停排", message="未下发其余任务")
            else:
                result = node.call(
                    "library/scaling",
                    {
                        "hardware": node.name,
                        "runs": [
                            {"run": t["run"], "repeat": t["repeat"]}
                            for t in job["tasks"]
                        ],
                    },
                )
                require(
                    len(result["groups"]) == 1
                    and not result.get("issues")
                    and all(
                        not r["blocked"] for r in result["groups"][0]["configurations"]
                    ),
                    "计时不可比，保留 Run ID 供复核",
                )
                rows = result["groups"][0]["configurations"]
                require(
                    {r["tp"] for r in rows} == set(job["params"]["tp"])
                    and sorted(
                        (r["tp"], v["id"], v["repeat"]) for r in rows for v in r["runs"]
                    )
                    == sorted((t["tp"], t["run"], t["repeat"]) for t in job["tasks"]),
                    "计时轮次与批次不一致",
                )
                result["goal"] = job["params"]["goal"]
                if job.get("reference"):
                    result["groups"][0]["reference"] = job["reference"]
                save(path.with_suffix(".report.json"), result)
                update(job, status="完成")
        except Exception as e:
            if current is not None:
                update(current, status="待核对")
            update(
                job,
                status="已暂停",
                message=(
                    str(e)
                    if isinstance(e, Problem)
                    else "节点或归档异常。请核对原运行，未自动重发。"
                ),
            )
        finally:
            with self.lock:
                self.active = None

    def report(self, identifier):
        require(self.catalog[identifier]["status"] == "完成", "报告尚不可用")
        return json.loads(
            (self.folder / (identifier + ".report.json")).read_text(encoding="utf8")
        )
