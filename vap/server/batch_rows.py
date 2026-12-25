"""What one run of a collection changes: options, values, checks, JSON in and out."""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from vap.config import VAPConfig, parallel_sizes
from vap.pipelines.services.benchmark import timed_bench_args
from vap.remote import ssh
from vap.remote.pipeline import MODEL_ROOT
from vap.runtime_paths import VAP_CACHE_DIR
from vap.validation import validate_config_payload, value_fault

PARTS = {"vllm": "vllm_deploy_cfg", "bench": "vllm_bench_cfg"}
MAX_ROWS = 512
MAX_REPEAT = 100
MAX_TEXT = 2_000_000
VERSION = 1
_SHARED_LOCKED = {"--model", "--host", "--port"}
LOCKED = {
    "vllm": _SHARED_LOCKED,
    "bench": _SHARED_LOCKED
    | {
        "--base-url",
        "--profile",
        "--save-result",
        "--save-detailed",
        "--append-result",
        "--result-dir",
        "--result-filename",
    },
}
SHORT = {
    "tp": ("vllm", "--tensor-parallel-size"),
    "pp": ("vllm", "--pipeline-parallel-size"),
    "dp": ("vllm", "--data-parallel-size"),
    "concurrency": ("bench", "--max-concurrency"),
    "num_prompts": ("bench", "--num-prompts"),
}
SECRET = re.compile(
    r"TOKEN|SECRET|PASSW|API_?KEY|ACCESS_?KEY|CREDENTIAL", re.IGNORECASE
)
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")


# --- the options of an image -------------------------------------------------


_seen: dict[tuple[str, str], dict[str, Any]] = {}


def _cache(host: str, config: VAPConfig) -> Path:
    # A tag can move to another image, so the image itself is the key.
    try:
        found = ssh.run(
            host, ["docker", "image", "inspect", "-f", "{{.Id}}", config.docker_image]
        )
    except ssh.CommandFailed as exc:
        if "no such image" in str(exc).lower():
            raise RuntimeError(f"{host} 上没有镜像 {config.docker_image}") from None
        raise
    key = hashlib.sha256(found.strip()).hexdigest()[:24]
    return VAP_CACHE_DIR / "options" / f"{key}.json"


def _probe(host: str, config: VAPConfig, rows: list[dict], listing: bool) -> dict:
    source = (Path(ssh.__file__).with_name("options_probe.py")).read_text("utf-8")
    model = f"{MODEL_ROOT}/{config.model_cfg.model_name}"
    job = json.dumps({"rows": rows, "listing": listing, "model": model})
    program = source.replace("__JOB__", repr(job), 1).replace("\r\n", "\n")
    root = config.model_cfg.model_path
    command = ["docker", "run", "--rm", "-i", "--network", "none"]
    command += ["--env", "HF_HUB_OFFLINE=1"]
    command += ["--mount", f"type=bind,source={root},target={MODEL_ROOT},readonly"]
    command += ["--entrypoint", "python3", config.docker_image, "-"]
    reply = ssh.run(host, command, data=program.encode(), timeout=600)
    for line in reply.decode("utf-8", "replace").splitlines():
        if line.startswith("@@"):
            return json.loads(line[2:])
    raise RuntimeError("镜像里的 vLLM 没有返回参数清单")


def options(base: dict[str, Any], fresh: bool = False) -> dict[str, Any]:
    """Every option this image knows, read from the image once."""
    config = VAPConfig.model_validate(base)
    key = (config.host, config.docker_image)
    if key in _seen and not fresh:
        return _seen[key]
    path = _cache(config.host, config)
    if path.is_file():
        data = json.loads(path.read_text("utf-8"))
    else:
        found = _probe(config.host, config, [], True)
        data = {"version": found["version"], **found["options"]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    _seen[key] = data
    return data


_shapes: dict[tuple[str, str], dict[str, int]] = {}


def shape(base: dict[str, Any]) -> dict[str, int]:
    """What limits the layouts of a model. Without it every layout is offered and vLLM
    judges them before the start."""
    config = VAPConfig.model_validate(base)
    folder = f"{config.model_cfg.model_path.rstrip('/')}/{config.model_cfg.model_name}"
    key = (config.host, folder)
    if key not in _shapes:
        try:
            raw = json.loads(ssh.run(config.host, ["cat", f"{folder}/config.json"]))
            raw = raw.get("text_config") or raw
        except (ssh.CommandFailed, ValueError, AttributeError):
            return {}
        names = {
            "heads": ("num_attention_heads",),
            "kv_heads": ("num_key_value_heads",),
            "layers": ("num_hidden_layers",),
            "experts": ("num_experts", "num_local_experts", "n_routed_experts"),
        }
        found = {
            k: next((raw[n] for n in every if raw.get(n)), 0)
            for k, every in names.items()
        }
        if found.get("kv_heads") == found.get("heads"):
            found.pop("kv_heads", None)
        # A model in one file has no index, then nothing is said about its size.
        with contextlib.suppress(ssh.CommandFailed, ValueError, KeyError, TypeError):
            index = json.loads(
                ssh.run(config.host, ["cat", f"{folder}/model.safetensors.index.json"])
            )
            found["weights"] = int(index["metadata"]["total_size"])
        _shapes[key] = {k: v for k, v in found.items() if type(v) is int and v > 0}
    return _shapes[key]


def _dashed(name: str) -> str:
    name = name.strip()
    if not name.startswith("-"):
        name = "--" + name
    return re.sub(r"_", "-", name)


def _option(known: dict, part: str, name: str) -> dict | None:
    return next((o for o in known[part] if name in o["names"]), None)


def _nearest(known: dict, part: str, name: str) -> str:
    names = [o["name"] for o in known[part]]
    start = [n for n in names if n.startswith(name)]
    close = start or difflib.get_close_matches(name, names, 1, 0.75)
    return close[0] if close else ""


# --- one row -----------------------------------------------------------------


def _canonical(args: Any, part: str, known: dict, where: str) -> dict[str, Any]:
    """Long option names; a switch becomes true or false."""
    if not isinstance(args, dict):
        raise ValueError(f'{where}的 {part} 要写成 {{"参数名": 值}}')
    result: dict[str, Any] = {}
    for raw, value in args.items():
        name = _dashed(str(raw))
        option = _option(known, part, name)
        if option and option["kind"] == "switch":
            value = True if value is None else value
            if option["off"] and name.startswith("--no-") and isinstance(value, bool):
                value = not value
        if option:
            name = option["name"]
        if name in result:
            raise ValueError(f"{where}里 {name} 写了两次")
        result[name] = value
    return result


def tidy(raw: Any, known: dict, where: str = "这一条") -> dict[str, Any]:
    """Bring one experiment into the stored form. Wrong values stay for the user to fix."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where}不是一个 {{…}}")
    extra = raw.keys() - {"repeat", "trace", "env", *PARTS, *SHORT}
    if extra:
        raise ValueError(f"{where}有不认识的字段 {sorted(extra)[0]}")
    row = {
        part: _canonical({} if raw.get(part) is None else raw[part], part, known, where)
        for part in PARTS
    }
    for key, (part, name) in SHORT.items():
        if raw.get(key) is None:
            continue
        if name in row[part]:
            raise ValueError(f"{where}里 {key} 和 {name} 重复了")
        row[part][name] = raw[key]
    env = {} if raw.get("env") is None else raw["env"]
    if not isinstance(env, dict):
        raise ValueError(f'{where}的 env 要写成 {{"变量名": "值"}}')
    for name, value in env.items():
        if not ENV_NAME.fullmatch(name):
            raise ValueError(f"{where}的环境变量名不对：{name[:60]}")
        if isinstance(value, (dict, list)):
            raise ValueError(f"{where}的环境变量 {name} 要是文字")
    row["env"] = {k: "" if v is None else str(v) for k, v in env.items()}
    row["repeat"] = raw.get("repeat", 1)
    row["trace"] = raw.get("trace", False)
    if not isinstance(row["trace"], bool):
        raise ValueError(f"{where}的 trace 只能是 true 或 false")
    return row


def _number(value: Any, whole: bool) -> int | float | str:
    if isinstance(value, bool):
        raise ValueError
    if whole:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError
        return int(value)
    number = float(value)
    if not math.isfinite(number):
        return str(value).strip()
    return int(number) if number.is_integer() else number


def _value(option: dict, value: Any) -> Any:
    """The value as the command line needs it."""
    name = option["name"]
    if option["kind"] == "switch":
        if value is True or (value is False and option["off"]):
            return value
        raise ValueError(f"{name} 只能是{'开或关' if option['off'] else '开'}")
    if value is None or value == "":
        raise ValueError(f"{name} 还没有填值")
    if option["choices"]:
        if str(value) not in option["choices"]:
            raise ValueError(f"{name} 只能选 {'、'.join(option['choices'])}")
        return value
    if option["kind"] in ("int", "float"):
        try:
            return _number(value, option["kind"] == "int")
        except (TypeError, ValueError):
            what = "整数" if option["kind"] == "int" else "数字"
            raise ValueError(f"{name} 要填{what}") from None
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} 的值不对")
    return value


def configure(
    base: dict, row: dict, known: dict, trace: bool | None = None
) -> dict[str, Any]:
    """The full configuration of one run. Raises with the reason if it cannot work."""
    config = deepcopy(base)
    # The switch of the base configuration must not decide this silently.
    wanted = row.get("trace", False) if trace is None else trace
    config["profiler_cfg"] |= {"enable": wanted, "two_pass": False}
    repeat = row["repeat"]
    if type(repeat) is not int or not 1 <= repeat <= MAX_REPEAT:
        raise ValueError(f"轮次要填 1 到 {MAX_REPEAT} 的整数")
    for part, section in PARTS.items():
        for name, value in row[part].items():
            if name in LOCKED[part]:
                raise ValueError(f"{name} 由 VAP 设置，不能改")
            option = _option(known, part, name)
            if option is None:
                near = _nearest(known, part, name)
                raise ValueError(
                    f"没有参数 {name}" + (f"，是不是 {near}" if near else "")
                )
            value = _value(option, value)
            if fault := value_fault(name, value):
                raise ValueError(f"{name} {fault}")
            args = config[section]
            for alias in option["names"]:
                args.pop(alias, None)
            if value is False:
                args[next(n for n in option["names"] if n.startswith("--no-"))] = None
            else:
                args[name] = None if value is True else value
    env = config["container_cfg"].setdefault("env_vars", {})
    for name, value in row["env"].items():
        if value == "" and SECRET.search(name):
            raise ValueError(f"要填写环境变量 {name}")
        env[name] = value
    _fit(config)
    accept(config)
    return config


def accept(config: dict) -> None:
    result = validate_config_payload(config)
    if not result["valid"]:
        first = result["errors"][0]
        raise ValueError(f"{first.get('path', '')} {first.get('message', '')}".strip())


def _fit(config: dict) -> None:
    deploy, bench = config["vllm_deploy_cfg"], config["vllm_bench_cfg"]
    tp, pp, dp, _ = parallel_sizes(deploy)
    devices = config["container_cfg"]["devices"]
    if tp * pp * dp > len(devices):
        raise ValueError(f"要 {tp * pp * dp} 张卡，只选了 {len(devices)} 张")
    config["container_cfg"]["devices"] = devices[: tp * pp * dp]
    if bench.get("--dataset-name") != "random":
        return
    sizes = [deploy.get("--max-model-len")]
    sizes += [bench.get(k) for k in ("--random-input-len", "--random-output-len")]
    if all(str(s).isdigit() for s in sizes):
        limit, need = int(sizes[0]), int(sizes[1]) + int(sizes[2])
        if need > limit:
            raise ValueError(
                f"输入加输出共 {need}，超过 --max-model-len {limit}，请求会全部失败"
            )


def faults(base: dict, rows: list[dict], known: dict) -> list[str]:
    """Reason per row, without leaving this computer. Empty when none is found."""
    found = []
    for row in rows:
        try:
            configure(base, row, known)
            found.append("")
        except ValueError as exc:
            found.append(str(exc))
    return found


def rehearse(base: dict, rows: list[dict], known: dict) -> dict[str, Any]:
    """Let the vLLM of the image judge the rows. Uses no GPU."""
    configs = [configure(base, row, known) for row in rows]
    # The unchanged configuration tells whether the image can be asked at all.
    jobs = [_job(c) for c in (base, *configs)]
    config = VAPConfig.model_validate(base)
    errors = _probe(config.host, config, jobs, False)["errors"]
    plain, said = errors[0], errors[1:]
    label = {"vllm": "", "bench": "压测参数：", "config": ""}
    unsure = plain is not None and plain[0] == "config"
    wrong = [
        "" if e is None or (unsure and e[0] == "config") else label[e[0]] + e[1]
        for e in said
    ]
    return {"errors": wrong, "unsure": plain[1] if unsure else ""}


def _job(payload: dict) -> dict[str, Any]:
    config = VAPConfig.model_validate(payload)
    return {
        "vllm": config.vllm_deploy_args(),
        "bench": timed_bench_args(config),
        "env": config.container_cfg.env_vars or {},
        "cards": config.parallel_world_size,
    }


# --- JSON --------------------------------------------------------------------


def _same(a: Any, b: Any) -> bool:
    return a == b if isinstance(a, bool) or isinstance(b, bool) else str(a) == str(b)


def _tail(name: Any) -> str:
    return str(name).rstrip("/").rsplit("/", 1)[-1]


def shared(base: dict, known: dict) -> dict[str, Any]:
    """What all runs of a collection have in common."""
    result = {
        part: _canonical(base[key], part, known, "") for part, key in PARTS.items()
    }
    env = base["container_cfg"].get("env_vars") or {}
    return result | {"env": {k: str(v) for k, v in env.items()}}


def _from_config(
    raw: dict, base: dict, known: dict, where: str, notes: list[str]
) -> dict:
    """A configuration exported by the launch page, as changes to this collection."""
    given = {
        part: _canonical(raw.get(key) or {}, part, known, where)
        for part, key in PARTS.items()
    }
    env = (raw.get("container_cfg") or {}).get("env_vars") or {}
    given["env"] = {k: str(v) for k, v in env.items()}
    ours = shared(base, known)
    row: dict[str, Any] = {"repeat": 1}
    if (raw.get("profiler_cfg") or {}).get("enable"):
        notes.append("批量实验默认不抓 Trace，需要的话在清单里打开")
    for part, values in given.items():
        locked = LOCKED.get(part, set())
        row[part] = {
            k: v
            for k, v in values.items()
            if k not in locked and not (k in ours[part] and _same(v, ours[part][k]))
        }
        notes += [
            f"{where}没有写 {k}，会用这里的 {v}"
            for k, v in ours[part].items()
            if k not in values and k not in locked
        ]
    return tidy(row, known, where)


def _elsewhere(model: Any, host: Any, base: dict, notes: list[str]) -> None:
    ours = base["model_cfg"]["model_name"]
    if model and _tail(model) != _tail(ours):
        notes.append(f"文件里的模型是 {model}，这里会用 {ours}")
    if host and host != base["host"]:
        notes.append(f"文件里的机器是 {host}，这里会用 {base['host']}")


def load(text: str, base: dict, known: dict) -> dict[str, Any]:
    """Experiments from pasted text. Structure must be right; values may be wrong."""
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise ValueError("文件太大，最多 2 MB")
    try:
        data = json.loads(text.lstrip("\ufeff"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"第 {exc.lineno} 行第 {exc.colno} 个字附近格式不对") from None
    except RecursionError:
        raise ValueError("嵌套太深") from None
    single = data if isinstance(data, dict) else {}
    items = single.get("experiments", [data]) if single else data
    if not isinstance(items, list) or not items:
        raise ValueError("里面没有实验")
    if len(items) > MAX_ROWS:
        raise ValueError(f"有 {len(items)} 条，一次最多 {MAX_ROWS} 条")
    if isinstance(single.get("version"), int) and single["version"] > VERSION:
        raise ValueError("这个文件来自更新的版本，请先升级 VAP")
    notes: list[str] = []
    theirs = single.get("shared")
    if isinstance(theirs, dict):
        _elsewhere(theirs.get("model"), theirs.get("host"), base, notes)
        _compare(
            tidy({k: theirs.get(k) for k in (*PARTS, "env")}, known, "shared "),
            base,
            known,
            notes,
        )
    rows, ignored = [], set()
    for index, item in enumerate(items, 1):
        where = f"第 {index} 条"
        if isinstance(item, dict) and isinstance(item.get("vllm_deploy_cfg"), dict):
            _elsewhere(
                (item.get("model_cfg") or {}).get("model_name"),
                item.get("host"),
                base,
                notes,
            )
            row = _from_config(item, base, known, where, notes)
        else:
            row = tidy(item, known, where)
        for part, names in LOCKED.items():
            for name in names & row[part].keys():
                ignored.add(name)
                del row[part][name]
        rows.append(row)
    if ignored:
        notes.append("、".join(sorted(ignored)) + " 由 VAP 设置，已忽略")
    name = single.get("name")
    return {
        "rows": rows,
        "notes": list(dict.fromkeys(notes)),
        "name": name if isinstance(name, str) else "",
    }


def _compare(theirs: dict, base: dict, known: dict, notes: list[str]) -> None:
    ours = shared(base, known)
    for part, mine in ours.items():
        for name in dict.fromkeys([*theirs[part], *mine]):
            if name in LOCKED.get(part, set()) or (
                part == "env" and SECRET.search(name)
            ):
                continue
            a, b = theirs[part].get(name), mine.get(name)
            if name in theirs[part] and name in mine and _same(a, b):
                continue
            left = f"是 {a}" if name in theirs[part] else "没有"
            right = f"是 {b}" if name in mine else "没有"
            notes.append(f"共用参数 {name}：文件里{left}，这里{right}，会按这里的跑")


def dump(name: str, base: dict, rows: list[dict], known: dict) -> dict[str, Any]:
    """A file `load` can read again. Secrets are left out."""
    hidden: set[str] = set()

    def safe(env: dict[str, str]) -> dict[str, str | None]:
        hidden.update(k for k in env if SECRET.search(k))
        return {k: None if SECRET.search(k) else v for k, v in env.items()}

    common = shared(base, known)
    common["env"] = safe(common["env"])
    data = {
        "vap": "collection",
        "version": VERSION,
        "name": name,
        "shared": {
            "model": base["model_cfg"]["model_name"],
            "host": base["host"],
            **common,
        },
        "experiments": [
            {
                **{part: row[part] for part in PARTS if row[part]},
                **({"env": safe(row["env"])} if row["env"] else {}),
                "repeat": row["repeat"],
                **({"trace": True} if row.get("trace") else {}),
            }
            for row in rows
        ],
    }
    return {"data": data, "hidden": sorted(hidden)}
