"""Agent tools for the pages around a run: machine test, batch experiments, recommendation."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from vap.agent.analysis import object_schema
from vap.agent.runtime import APPLY, PAGE, AgentTool, VAPAgentRuntime
from vap.server import batch, batch_rows, explain, machine_test, recommend
from vap.server.artifacts import current_config_payload
from vap.server.batch_rows import SECRET

HIDDEN = "(hidden)"
_ENVIRONMENTS = ("env", "env_vars")


# --- secrets -----------------------------------------------------------------


def hide(value: Any) -> Any:
    """A copy without the secrets of any environment, fit to leave this computer."""
    if isinstance(value, list):
        return [hide(v) for v in value]
    if not isinstance(value, dict):
        return value
    return {
        key: (
            {k: HIDDEN if v and SECRET.search(k) else v for k, v in item.items()}
            if key in _ENVIRONMENTS and isinstance(item, dict)
            else hide(item)
        )
        for key, item in value.items()
    }


def reveal(config: dict[str, Any]) -> dict[str, Any]:
    """Put back the secrets the model never saw."""
    config = deepcopy(config)
    env = (config.get("container_cfg") or {}).get("env_vars") or {}
    ours = (page_config().get("container_cfg") or {}).get("env_vars") or {}
    for name, value in env.items():
        if value == HIDDEN:
            if name not in ours:
                raise ValueError(f"环境变量 {name} 的值没有提供，请在页面上填写")
            env[name] = ours[name]
    return config


def page_config() -> dict[str, Any]:
    """The configuration the user is looking at, or else the saved one."""
    config = PAGE.get().get("config")
    return config if isinstance(config, dict) else current_config_payload()


def chosen_config(args: dict[str, Any]) -> dict[str, Any]:
    config = args.get("config")
    return reveal(config) if isinstance(config, dict) and config else page_config()


# --- answers short enough for the model --------------------------------------


def _change(row: dict[str, Any]) -> dict[str, Any]:
    return {k: hide({k: row[k]})[k] for k in ("vllm", "bench", "env") if row.get(k)}


def collection(args: dict[str, Any]) -> dict[str, Any]:
    item = batch.answer({"action": "get", "id": args.get("id")})
    config = item["config"]
    keep = (
        "status",
        "run",
        "tok_s",
        "ttft_ms",
        "tpot_ms",
        "error",
        "extra",
        "trace_state",
    )
    return {
        **{k: item.get(k) for k in ("id", "name", "state", "note")},
        "model": config["model_cfg"]["model_name"],
        "host": config["host"],
        "devices": config["container_cfg"]["devices"],
        "shared": hide(item.get("shared")),
        "experiments": [
            {
                "number": number,
                "row": row["id"],
                "changes": _change(row),
                "runs": [
                    {k: run[k] for k in keep if run.get(k) is not None}
                    for run in row["runs"]
                ],
            }
            for number, row in enumerate(item["rows"], 1)
        ],
    }


def find_options(args: dict[str, Any]) -> dict[str, Any]:
    words = str(args.get("query") or "").lower().replace("_", "-").split()
    if not words:
        raise ValueError("query is required")
    known = batch.answer({"action": "options", **_target(args)})["options"]
    keep = ("name", "kind", "default", "choices", "help")
    everything = [
        (part, option) for part in ("vllm", "bench") for option in known[part]
    ]
    exact = {w.lstrip("-") for w in words}
    # Several names at once ask for each of them.
    found = (
        [
            (part, o)
            for part, o in everything
            if exact & {n.lstrip("-").lower() for n in o["names"]}
        ]
        if len(words) > 1
        else []
    )
    found = found or [
        (part, o)
        for part, o in everything
        if all(w in f"{' '.join(o['names'])} {o['help']}".lower() for w in words)
    ]
    found = [{"part": part, **{k: option[k] for k in keep}} for part, option in found]
    found.sort(key=lambda o: not all(w in o["name"] for w in words))
    return {"version": known["version"], "matches": len(found), "options": found[:15]}


def recommendation(args: dict[str, Any]) -> dict[str, Any]:
    found = recommend.answer(args)
    mean = lambda value: round(value["mean"], 3) if value else None  # noqa: E731
    groups = []
    for group in found["groups"]:
        points = [
            {
                "index": index,
                "settings": hide(p["differs"]),
                **{
                    k: p[k]
                    for k in ("parallel", "gpus", "concurrency", "meets", "kv_full")
                },
                "runs": len(p["runs"]),
                "output_tok_s": mean(p["output_tok_s"]),
                "tpot_ms": mean(p["tpot_ms_mean"]),
                "ttft_ms": mean(p["ttft_ms_mean"]),
                "share_within_limits": mean((p.get("goodput") or {}).get("share")),
                "cards": [d.rsplit("/", 1)[-1] for d in p["devices"]],
                "card_faults": len(p["faults"] or []),
            }
            for index, p in enumerate(group["points"])
        ]
        facts = ("model", "host", "image", "runner", "input", "output", "choice")
        groups.append({**{k: group[k] for k in facts}, "points": points})
    return {"groups": groups}


# --- the page itself ----------------------------------------------------------


def _differences(old: dict[str, Any], new: dict[str, Any]) -> list[list[str]]:
    old, new = hide(old), hide(new)
    parts = [
        ("", old["vllm_deploy_cfg"], new["vllm_deploy_cfg"]),
        ("压测 ", old["vllm_bench_cfg"], new["vllm_bench_cfg"]),
        (
            "",
            old["container_cfg"].get("env_vars") or {},
            new["container_cfg"].get("env_vars") or {},
        ),
        ("", old["model_cfg"], new["model_cfg"]),
        (
            "",
            {
                "镜像": _image(old),
                "显卡": _cards(old["container_cfg"].get("devices")),
                "抓 Trace": old["profiler_cfg"]["enable"],
            },
            {
                "镜像": _image(new),
                "显卡": _cards(new["container_cfg"].get("devices")),
                "抓 Trace": new["profiler_cfg"]["enable"],
            },
        ),
    ]
    absent = object()
    show = lambda v: (
        "没有" if v is absent else "开" if v is None else _text(v)
    )  # noqa: E731
    return [
        [prefix + name, f"{show(a.get(name, absent))} → {show(b.get(name, absent))}"]
        for prefix, a, b in parts
        for name in dict.fromkeys([*a, *b])
        if a.get(name, absent) != b.get(name, absent)
    ]


def _image(config: dict[str, Any]) -> str:
    box = config["container_cfg"]
    return f"{box.get('image_name')}:{box.get('image_tag')}"


def change_config(args: dict[str, Any]) -> dict[str, Any]:
    page = PAGE.get()
    if page.get("page") != "环境配置" or not isinstance(page.get("config"), dict):
        raise ValueError("只有在“环境配置”页面才能改配置")
    old = page["config"]
    config = deepcopy(old)
    box = config["container_cfg"]
    if args.get("model"):
        config["model_cfg"]["model_name"] = str(args["model"])
    if args.get("image"):
        box["image_name"], _, box["image_tag"] = str(args["image"]).rpartition(":")
    if args.get("devices"):
        box["devices"] = args["devices"]
    row = {k: args[k] for k in ("vllm", "bench", "env") if args.get(k)}
    row["env"] = {k: v for k, v in (row.get("env") or {}).items() if v != HIDDEN}
    known = batch_rows.options(config)
    trace = args.get("trace", old["profiler_cfg"]["enable"])
    # A run takes only the cards it needs; the page keeps the user's whole choice.
    chosen = box["devices"]
    config = batch_rows.configure(
        config, batch_rows.tidy(row, known), known, bool(trace)
    )
    config["container_cfg"]["devices"] = chosen
    config["profiler_cfg"]["two_pass"] = bool(
        trace and old["profiler_cfg"].get("two_pass")
    )
    page["config"] = page[APPLY] = config
    return {"changed": _differences(old, config) or "nothing"}


# --- actions -----------------------------------------------------------------


def _target(args: dict[str, Any]) -> dict[str, Any]:
    devices = {"devices": args["devices"]} if args.get("devices") else {}
    if args.get("id"):
        return {"id": args["id"], **devices}
    return {"config": chosen_config(args), **devices}


def _experiments(args: dict[str, Any]) -> dict[str, Any]:
    return {**_target(args), "rows": args.get("experiments"), "name": args.get("name")}


def add_experiments(args: dict[str, Any]) -> dict[str, Any]:
    item = batch.answer({"action": "add", **_experiments(args)})
    if "errors" in item:
        return {"started": False, "errors": item["errors"]}
    return {
        "started": True,
        "id": item["id"],
        "name": item["name"],
        "unsure": item["unsure"],
    }


def control(args: dict[str, Any]) -> dict[str, Any]:
    if args.get("action") not in ("start", "pause", "stop", "retry", "trace"):
        raise ValueError("action must be start, pause, stop, retry or trace")
    item = batch.answer({k: args.get(k) for k in ("action", "id", "row")})
    return {k: item[k] for k in ("id", "name", "state", "note")}


def _tested(args: dict[str, Any]) -> dict[str, Any]:
    return {k: args.get(k) for k in ("host", "devices", "weights")}


# --- what the user approves --------------------------------------------------


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _cards(devices: Any) -> str:
    return "、".join(str(d).rsplit("renderD", 1)[-1] for d in devices or []) or "未选"


def _words(row: dict[str, Any]) -> str:
    row = hide(row)
    parts = [
        f"{k} {_text(v)}"
        for part in ("vllm", "bench")
        for k, v in (row.get(part) or {}).items()
    ]
    parts += [f"{k}={v}" for k, v in (row.get("env") or {}).items()]
    parts += [f"{k} {_text(v)}" for k, v in row.items() if k in batch_rows.SHORT]
    return "，".join(parts) or "基础配置"


def run_plan(args: dict[str, Any]) -> list[list[str]]:
    config = hide(chosen_config(args))
    box = config.get("container_cfg") or {}
    options = lambda key: " ".join(  # noqa: E731
        k if v is None else f"{k} {_text(v)}"
        for k, v in (config.get(key) or {}).items()
    )
    return [
        ["机器", config.get("host") or "本机"],
        ["模型", (config.get("model_cfg") or {}).get("model_name", "")],
        ["镜像", f"{box.get('image_name')}:{box.get('image_tag')}"],
        ["显卡", _cards(box.get("devices"))],
        ["vLLM 参数", options("vllm_deploy_cfg")],
        ["压测参数", options("vllm_bench_cfg")],
        ["环境变量", _text(box.get("env_vars") or {})],
        [
            "采集 Trace",
            "是" if (config.get("profiler_cfg") or {}).get("enable") else "否",
        ],
    ]


def batch_plan(args: dict[str, Any]) -> list[list[str]]:
    rows = args.get("experiments")
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("experiments must be a list of objects")
    # Nobody should be asked to approve rows that cannot start.
    wrong = batch.answer({"action": "check", **_experiments(args)})["errors"]
    if any(wrong):
        raise ValueError(
            "；".join(f"第 {i} 条：{e}" for i, e in enumerate(wrong, 1) if e)
        )
    if args.get("id"):
        item = batch.answer({"action": "get", "id": args["id"]})
        config, place = item["config"], f"追加到 {item['name']}"
    else:
        config, place = chosen_config(args), f"新建 {args.get('name') or ''}"
    lines = [
        ["Collection", place],
        ["机器", config.get("host") or ""],
        ["模型", config["model_cfg"]["model_name"]],
        ["显卡", _cards(args.get("devices") or config["container_cfg"].get("devices"))],
    ]
    for number, row in enumerate(rows, 1):
        text = f"{_words(row)} × {row.get('repeat', 1)}"
        lines.append(
            [f"第 {number} 条", text + ("，抓 Trace" if row.get("trace") else "")]
        )
    return lines


def control_plan(args: dict[str, Any]) -> list[list[str]]:
    item = batch.answer({"action": "get", "id": args.get("id")})
    names = {
        "start": "继续运行",
        "pause": "跑完这次后暂停",
        "stop": "立即停止",
        "retry": "重跑失败的",
        "trace": "补抓 Trace（重跑一次）",
    }
    lines = [
        ["Collection", item["name"]],
        ["操作", names.get(args.get("action"), "未知")],
    ]
    ids = [row["id"] for row in item["rows"]]
    if args.get("row") in ids:
        lines.append(["实验", f"第 {ids.index(args['row']) + 1} 条"])
    return lines


def test_plan(args: dict[str, Any]) -> list[list[str]]:
    return [
        ["机器", str(args.get("host"))],
        ["显卡", _cards(args.get("devices"))],
        ["说明", "测试期间这几张卡会被占满"],
    ]


# --- registration ------------------------------------------------------------


_TEXT = {"type": "string"}
_DEVICES = {
    "type": "array",
    "items": _TEXT,
    "description": "Paths such as /dev/dri/renderD128.",
}
_BASE = {
    "id": {"type": "string", "description": "Existing collection. Omit for a new one."},
    "config": {
        "type": "object",
        "description": "Full base config. Omit to use the config of the user's page.",
    },
    "devices": _DEVICES,
}
_EXPERIMENTS = {
    "type": "array",
    "minItems": 1,
    "maxItems": 64,
    "description": "Each item lists only what differs from the base config.",
    "items": object_schema(
        {
            "vllm": {"type": "object", "description": 'e.g. {"--max-num-seqs": 128}'},
            "bench": {
                "type": "object",
                "description": 'e.g. {"--max-concurrency": 64}',
            },
            "env": {"type": "object"},
            "repeat": {"type": "integer", "minimum": 1, "maximum": 100},
            "trace": {
                "type": "boolean",
                "description": "Also capture one trace. Default false.",
            },
        }
    ),
}
_CARDS = {"host": _TEXT, "devices": _DEVICES}


def register(runtime: VAPAgentRuntime) -> None:
    def add(
        name, safety, description, handler, properties=None, required=(), plan=None
    ):
        runtime.register_tool(
            AgentTool(
                name=name,
                description=description,
                safety=safety,
                parameters=object_schema(properties or {}, list(required)),
                handler=handler,
                plan=plan,
            )
        )

    add(
        "change_config",
        "safe",
        "Change the config the user is editing on the 环境配置 page. Give only what changes. "
        "The page shows it at once and the user can undo it. Starts nothing.",
        change_config,
        {
            "vllm": {
                "type": "object",
                "description": 'e.g. {"--tensor-parallel-size": 4}',
            },
            "bench": {
                "type": "object",
                "description": 'e.g. {"--max-concurrency": 64}',
            },
            "env": {"type": "object"},
            "devices": _DEVICES,
            "model": {"type": "string", "description": "Folder below the model root."},
            "image": {"type": "string", "description": "name:tag"},
            "trace": {"type": "boolean"},
        },
    )
    add(
        "get_machine",
        "read_only",
        "Newest hardware test values of a machine: compute, memory, link and disk speed "
        "per card, and faults. Empty when it was never tested.",
        lambda args: machine_test.overview(args),
        {"host": _TEXT},
        ["host"],
    )
    add(
        "get_machine_test",
        "read_only",
        "Progress of a running hardware test and the newest result for these cards.",
        lambda args: machine_test.status(args),
        _CARDS,
        ["host", "devices"],
    )
    add(
        "test_machine",
        "requires_approval",
        "Start the hardware test of these cards. It loads no model and runs in the "
        "background; read the result with get_machine_test.",
        lambda args: machine_test.start(_tested(args)),
        {
            **_CARDS,
            "weights": {
                "type": "string",
                "description": "Model folder for the disk test.",
            },
        },
        ["host", "devices"],
        test_plan,
    )
    add(
        "list_collections",
        "read_only",
        "List the collections of batch experiments, newest first.",
        lambda args: {"collections": batch.answer({"action": "list"})["items"][:50]},
    )
    add(
        "get_collection",
        "read_only",
        "Experiments of one collection: changed options, state, results, failure reasons.",
        collection,
        {"id": _TEXT},
        ["id"],
    )
    add(
        "find_options",
        "read_only",
        "Search the vLLM and benchmark options that the selected image really has.",
        find_options,
        {
            "query": {
                "type": "string",
                "description": "Words of the name or help text, or several exact names.",
            },
            **_BASE,
        },
        ["query"],
    )
    add(
        "check_experiments",
        "read_only",
        "Quick check of experiment rows. Returns one reason per row, empty when none is found.",
        lambda args: batch.answer({"action": "check", **_experiments(args)}),
        {**_BASE, "experiments": _EXPERIMENTS},
        ["experiments"],
    )
    add(
        "run_experiments",
        "requires_approval",
        "Add experiments to a new or existing collection and run them one after another. "
        "The vLLM of the image checks all rows first; nothing starts if one is wrong.",
        add_experiments,
        {**_BASE, "name": _TEXT, "experiments": _EXPERIMENTS},
        ["experiments"],
        batch_plan,
    )
    add(
        "control_collection",
        "requires_approval",
        "Continue, pause or stop a collection, retry the failed runs of one experiment, or "
        "run a finished experiment once more to get its trace.",
        control,
        {
            "id": _TEXT,
            "action": {
                "type": "string",
                "enum": ["start", "pause", "stop", "retry", "trace"],
            },
            "row": {
                "type": "string",
                "description": "Row id from get_collection, for retry and trace.",
            },
        },
        ["id", "action"],
        control_plan,
    )
    add(
        "recommend_layout",
        "read_only",
        "Rank the measured configurations of one collection for given limits. Only "
        "finished runs count.",
        recommendation,
        {
            "collection": {"type": "string", "description": "Collection id."},
            "ttft_s": {
                "type": "number",
                "description": "First token limit in seconds.",
            },
            "tpot_ms": {"type": "number", "description": "Time per token limit."},
            "share": {
                "type": "number",
                "description": "Share of requests within limits, 0-1.",
            },
            "gpus": {"type": "number", "description": "Most cards allowed."},
            "per_card": {"type": "boolean"},
        },
        ["collection"],
    )
    add(
        "explain_layout",
        "read_only",
        "Compare one measured run of a collection against what the tested hardware "
        "allows: per-token ms by part, layout limit, software gap and problems.",
        lambda args: explain.answer(args),
        {
            "collection": {"type": "string", "description": "Collection id."},
            "run": {
                "type": "string",
                "description": "Run directory name from get_collection or selected_run.",
            },
        },
        ["collection", "run"],
    )
