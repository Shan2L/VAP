"""How far a measured layout is from what the hardware allows, and where the time goes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vap.analysis import goodput, recommend
from vap.analysis.parallel import baseline, limit
from vap.analysis.parallel.layout import Plan
from vap.remote import machine
from vap.server import batch, settings
from vap.server.analysis import run_attribution
from vap.server.recommend import _load

PARTS = {
    "attention": ("注意力", "上限是把每个请求的 KV 读一遍"),
    "gemm": ("矩阵乘", "上限是把每个矩阵读一遍、算一遍"),
    "experts": ("专家层", "上限要看每步实际用到多少专家，还没有这个数据"),
    "linear": ("线性注意力", "还没算上限"),
    "router": ("专家路由", "还没算上限"),
    "small": ("归一化、采样等", "还没算上限"),
    "transfer": ("通信", "上限按这种并行必须传的数据量和最快的正常链路算"),
    "wait": ("互相等待", "先算完的卡等最慢的那张"),
    "bubble": ("PP 段间等待", "等上一段算完，或者等别的批次"),
    "idle": ("GPU 空闲", "卡上什么都没跑，多半在等 CPU 调度和采样"),
    "pause": ("停顿", "别的请求在算首 Token，或者自己被抢占"),
    "context": ("上下文变长", "生成得越多，注意力要读的内容越多"),
    "rest": ("Trace 和压测的差", "同样在生成开头，Trace 里的每 Token 时间和压测差多少"),
}
WAYS = {
    "all_reduce": "每层两次 all-reduce",
    "gather_scatter": "副本之间每层一次 all-gather 加一次 reduce-scatter",
    "split_experts": "专家层在所有卡之间做 all-gather 和 reduce-scatter，再在 TP 内收拢",
    "split_all": "注意力和专家层都用 all-gather 加 reduce-scatter，没有 all-reduce",
}


def _finished(item: dict[str, Any]) -> list[tuple[dict[str, Any], bool]]:
    """The finished runs of a collection, and whether each has a trace."""
    found = []
    for row in item["rows"]:
        for run in row["runs"]:
            folder = settings.LOGS_DIR / Path(run.get("run") or "-").name
            if run["status"] == "done" and (folder / "config.json").is_file():
                found.append((_load(folder), run.get("trace_state") == "ready"))
    return found


def _alike(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Only the layout and its cards differ. A tag can move to another build."""

    def settings_of(run: dict[str, Any]) -> dict[str, Any]:
        kept = recommend._settings(run)
        limit = kept.pop("--max-num-seqs", None)
        # A limit that the load never reaches changes nothing; replicas often need one.
        reached = limit is not None and not (
            isinstance(limit, int) and limit >= run["concurrency"]
        )
        return kept | ({"--max-num-seqs": limit} if reached else {})

    return (
        a["concurrency"] == b["concurrency"]
        and a["facts"].get("vllm") == b["facts"].get("vllm")
        and all(f(a) == f(b) for f in (recommend._shape, settings_of))
    )


def _base(
    target: dict[str, Any], runs: list[tuple[dict[str, Any], bool]]
) -> dict | None:
    """The smallest traced TP run that differs from the target only in its layout. It only
    tells the shapes of the matrices."""
    wanted = Plan.of(target["topology"]).tp
    fitting = []
    for run, traced in runs:
        tp = (run["topology"] or {}).get("tp")
        if traced and tp and Plan.of(run["topology"]) == Plan(tp):
            if _alike(run, target) and max(tp, wanted) % min(tp, wanted) == 0:
                fitting.append(run)
    return min(fitting, key=lambda r: (recommend._blocked(r), r["gpus"]), default=None)


def _repeat(
    target: dict[str, Any], runs: list[tuple[dict[str, Any], bool]]
) -> dict[str, Any] | None:
    """The traced and timed run of this configuration. Trace and benchmark have to be of
    the same run. One with a full KV cache is no repeat of the others."""
    same = [
        run
        for run, traced in runs
        if traced
        and run["bench"].get("tpot_ms_mean")
        and run["topology"] == target["topology"]
        and sorted(run["devices"]) == sorted(target["devices"])
        and _alike(run, target)
    ]
    return min(
        same,
        key=lambda run: (recommend._blocked(run), run["run"] != target["run"]),
        default=None,
    )


def _speeds(host: str) -> dict[str, float] | None:
    """Healthy cards and links from the newest test of most cards."""
    tests = machine.stored(host, "hardware")
    most = max((len(test["devices"]) for test in tests), default=0)
    return limit.speeds(
        next((t for t in reversed(tests) if len(t["devices"]) == most), None)
    )


def _exchange(found: dict[str, Any], plan: Plan) -> str | None:
    if plan.cards == 1 or not found.get("steps"):
        return None
    if found.get("way"):
        return f"{WAYS[found['way']]}。{found['fitting']:.0%} 的生成步次数一致"
    return "没认出这个镜像的通信方式，通信和等待没有分开"


def answer(args: dict[str, Any]) -> dict[str, Any]:
    if not args.get("collection") or not isinstance(args.get("run"), str):
        raise ValueError("请先选一个配置")
    runs = _finished(batch.answer({"action": "get", "id": args["collection"]}))
    target = next((run for run, _ in runs if run["run"] == args["run"]), None)
    if not target or not target["topology"]:
        raise ValueError("这个 Collection 里没有这次实验")
    trace = _repeat(target, runs)
    if not trace:
        return {"reason": "这一条没有 Trace，看不出时间花在哪。补抓一次就能分析。"}
    base = _base(target, runs)
    if not base:
        return {
            "reason": "还缺一条只用 TP、并发和其他设置都相同、并且抓了 Trace 的记录，用来读出矩阵大小。"
        }
    speed = _speeds(target["host"])
    if not speed:
        return {
            "reason": "这台机器还没做过硬件测试，算不出上限。请先到连接机器页测试。"
        }
    own = run_attribution(settings.LOGS_DIR / trace["run"], {})[0]
    source = run_attribution(settings.LOGS_DIR / base["run"], {})[0]
    pace = goodput.pace(settings.LOGS_DIR / trace["run"])
    gap = limit.gap(source, own, speed, trace["bench"]["tpot_ms_mean"], pace)
    if not gap:
        return {"reason": "这一条的 Trace 里没有连续的生成步，拆不出时间去向。"}
    rows = [
        {"key": key, "name": name, "note": note, **gap["parts"][key]}
        for key, (name, note) in PARTS.items()
        if abs(gap["parts"].get(key, {"ms": 0.0})["ms"]) >= 0.05
    ]
    known = [row for row in rows if row["limits"]]
    return {
        "trace_run": trace["run"],
        "shapes": {key: base[key] for key in ("run", "parallel")},
        "speed": speed,
        "measured_ms": gap["measured_ms"],
        "rows": rows,
        # Another layout can save the first, better software the second.
        "layout_ms": sum(
            max(0.0, row["limits"][1] - row["limits"][0]) for row in known
        ),
        "software_ms": sum(max(0.0, row["ms"] - row["limits"][1]) for row in known),
        "open_ms": sum(
            row["ms"] for row in rows if not row["limits"] and row["key"] != "rest"
        ),
        "shapeless_ms": gap["shapeless_ms"],
        "exchange": _exchange(gap["exchanges"], Plan.of(target["topology"])),
        "kv": gap["kv"] and {**gap["kv"], "asked": target["concurrency"]},
        "unlike": None if gap["typical"] else [gap["traced_ms"], gap["itl_ms"]],
        "problems": [row["text"] for row in baseline.problems(own)],
    }
