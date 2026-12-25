"""Which cards of a measured machine are faulty or slow, what that costs a run, and
which slow results belong to an image instead."""

from __future__ import annotations

from statistics import median
from typing import Any

from vap.analysis import comm_model

# Healthy cards of one model differ by a few percent; links by a little more.
CARD_TOLERANCE = 0.9
LINK_TOLERANCE = 0.8
LATENCY_TOLERANCE = 1.5
MIB = 1024**2
# RCCL adds work to every copy; below this share of the link something is wrong.
RCCL_SHARE = 0.5

KINDS = {
    "wrong_results": "同一计算得出不同结果（次）",
    "memory_errors": "显存读回的数据不对（个）",
    "compute": "矩阵算力偏低",
    "memory": "显存带宽偏低",
    "host_link": "主机到卡的带宽偏低",
    "link": "链路降级",
    "link_errors": "插槽链路传输出错（次）",
    "peer_bandwidth": "卡间带宽偏低",
    "peer_latency": "卡间延迟偏高",
    "peak": "峰值算力偏低",
    "copy": "拷贝带宽偏低",
    "dram": "主存带宽偏低",
    "cpu_memory": "访问内存偏慢，也可能是临时干扰，建议重测",
}


def _text(row: dict[str, Any]) -> str:
    value = row["value"]
    if row["typical"]:
        value = f"{value:.1f} {row['unit']}，同机典型值 {row['typical']:.1f}"
    return f"{' 与 '.join(row['nodes'])} {KINDS[row['kind']]}：{value}"


def nodes(profile: dict[str, Any]) -> list[str]:
    """Render node of every card, in the order the probe numbered them."""
    names = {card["pci"]: card["node"] for card in profile.get("cards") or []}
    return [names.get(pci, pci) for pci in profile.get("order") or []]


def _pairs(profile: dict[str, Any], largest: bool) -> dict[tuple[int, int], float]:
    """All-reduce time (us) of every two cards at the largest or smallest size."""
    rows = profile.get("pairs") or {}
    if not rows:
        return {}
    size = (max if largest else min)(rows, key=int)
    return {(i, j): us for i, j, us in rows[size]}


def pair_gb_s(profile: dict[str, Any]) -> dict[tuple[int, int], float]:
    """Two cards exchange the whole tensor once in each direction; without RCCL the
    slower direction of plain copies."""
    table = None if profile.get("pairs") else copies(profile)
    if table:
        return {
            (i, j): min(table[i][j], table[j][i])
            for j in range(len(table))
            for i in range(j)
            if table[i][j] and table[j][i]
        }
    size = max(map(int, profile.get("pairs") or {"0": None}))
    return {pair: size / us / 1e3 for pair, us in _pairs(profile, True).items()}


def _of(card: int, pairs: dict[tuple[int, int], float]) -> list[float]:
    return [value for pair, value in pairs.items() if card in pair]


def _usual(pairs: dict[tuple[int, int], float]) -> tuple[dict[int, float], float]:
    """Median of every card over its partners, and the median card: one bad card
    slows half the pairs of four, but only one of the four cards."""
    own = {i: median(_of(i, pairs)) for i in {i for pair in pairs for i in pair}}
    return own, median(own.values())


def copies(profile: dict[str, Any]) -> list[list[float | None]] | None:
    """GB/s from card (row) to card (column), without RCCL."""
    data = (profile.get("bench") or {}).get("transfers")
    if not data:
        return None
    cards = [place for place in data["places"] if place.startswith("G")]
    return [[data["gb_s"][a].get(b) for b in cards] for a in cards]


def _bench_faults(profile: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
    bench, found = profile.get("bench") or {}, []

    def low(kind, labels, values, unit, tolerance, what):
        known = [value for value in values if value]
        typical = median(known) if known else 0
        for label, value in zip(labels, values, strict=True):
            if value and value < tolerance * typical:
                row = {"kind": kind, "nodes": [label], "value": value}
                row |= {"typical": typical, "unit": unit}
                found.append(row | {"text": f"{_text(row)}（{what}）"})

    for name, values in (bench.get("peak_tops") or {}).items():
        low("peak", names, values, "T/s", CARD_TOLERANCE, name.upper())
    local = [row for row in bench.get("dram_gb_s") or [] if row[0] == row[1]]
    best = max((row[2] for row in local), default=0)
    # What the other CPUs reach tells slow memory from a slow or disturbed CPU.
    others: dict[int, float] = {}
    for cpu, node, speed in bench.get("dram_gb_s") or []:
        if cpu != node:
            others[node] = max(others.get(node, 0), speed)
    for row in local:
        if row[2] < LINK_TOLERANCE * best:
            reached = others.get(row[0], 0)
            slow = reached < LINK_TOLERANCE * max(others.values(), default=1)
            kind, name = ("dram", "主存") if slow else ("cpu_memory", "CPU")
            item = {"kind": kind, "nodes": [f"{name} {row[0]}"], "value": row[2]}
            item |= {"typical": best, "unit": "GB/s"}
            found.append(item | {"text": _text(item)})
    data = bench.get("transfers")
    if data:
        table = data["gb_s"]
        cpus = [place for place in data["places"] if place.startswith("C")]
        cards = [place for place in data["places"] if place.startswith("G")]
        for what, speed in (
            ("CPU 到卡", lambda card: max(table[cpu].get(card, 0) for cpu in cpus)),
            ("卡到 CPU", lambda card: max(table[card].get(cpu, 0) for cpu in cpus)),
        ):
            if cpus:
                values = [speed(card) for card in cards]
                low("copy", names, values, "GB/s", LINK_TOLERANCE, what)
    # Two cards form one pair: nothing to compare it with.
    between = copies(profile) or []
    if len(between) > 2:
        count = range(len(between))
        # Pairs on two CPU sockets are slower by design, so each card is judged by
        # its best partner.
        out = [max(v or 0 for v in between[i]) for i in count]
        into = [max(between[j][i] or 0 for j in count) for i in count]
        low("copy", names, out, "GB/s", LINK_TOLERANCE, "发往其他卡")
        low("copy", names, into, "GB/s", LINK_TOLERANCE, "从其他卡接收")
    return found


def _low(kind, names, values, tolerance, unit) -> list[dict[str, Any]]:
    """Cards below the median of all cards; with two cards nobody knows who is right."""
    if len(values) < 2 or None in values:
        return []
    typical, found = median(values), []
    for name, value in zip(names, values, strict=True):
        if value < tolerance * typical:
            row = {"kind": kind, "nodes": [name], "value": value, "typical": typical}
            found.append(row | {"unit": unit, "text": _text(row | {"unit": unit})})
    return found


def faults(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Cards or links that are faulty or slow, from the test without any image."""
    names, found = nodes(profile), []
    compute = profile.get("compute") or []

    def add(kind, card, value, typical=None, unit=""):
        row = {"kind": kind, "nodes": [names[card]], "value": value}
        row |= {"typical": typical, "unit": unit}
        found.append(row | {"text": _text(row)})

    results = [card.get("check") for card in compute]
    digests = [check["digest"] for check in results if check]
    for i, check in enumerate(results):
        if not check:
            continue
        # With two cards nobody can say which of two different results is right.
        usual = max(set(digests), key=digests.count)
        differs = check["digest"] != usual and digests.count(usual) > 1
        if check["wrong"] or differs:
            add("wrong_results", i, check["wrong"] or check["runs"])
        if check["memory_errors"]:
            add("memory_errors", i, check["memory_errors"], 0)
    speeds = [card.get("memory_gb_s") for card in compute]
    found += _low("memory", names, speeds, CARD_TOLERANCE, "GB/s")
    found += _bench_faults(profile, names)
    links = [
        (card.get("link_gt_s") or 0) * (card.get("link_width") or 0)
        for card in profile.get("cards") or []
    ]
    for card, link in zip(profile.get("cards") or [], links, strict=True):
        if 0 < link < max(links) and card["node"] in names:
            index = names.index(card["node"])
            add("link", index, f"{card['link_gt_s']:g} GT/s x{card['link_width']}")
        if card.get("link_errors") and card["node"] in names:
            add("link_errors", names.index(card["node"]), card["link_errors"])
    return found


# Hardware faults that would explain a slow result inside an image.
CAUSES = {
    "compute": {"peak", "memory", "wrong_results"},
    "peer_bandwidth": {"link", "copy"},
    "peer_latency": {"link", "copy"},
}


def _slow_pairs(profile: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
    found = []
    for kind, pairs, slow, unit in (
        (
            "peer_bandwidth",
            pair_gb_s(profile),
            lambda value, usual: value < LINK_TOLERANCE * usual,
            "GB/s",
        ),
        (
            "peer_latency",
            _pairs(profile, False),
            lambda value, usual: value > LATENCY_TOLERANCE * usual,
            "us",
        ),
    ):
        # Two cards form one pair: nothing to compare it with.
        if len(pairs) < 3:
            continue
        own, typical = _usual(pairs)
        bad = {i for i, value in own.items() if slow(value, typical)}
        rows = [([i], own[i]) for i in sorted(bad)]
        rows += [
            (pair, value)
            for pair, value in sorted(pairs.items())
            if slow(value, typical) and not bad & set(pair)
        ]
        for cards, value in rows:
            row = {"kind": kind, "nodes": [names[i] for i in cards], "value": value}
            row |= {"typical": typical, "unit": unit}
            found.append(row | {"text": _text(row)})
    return found


def _bytes(size: float) -> str:
    return f"{size / MIB:g} MiB" if size >= MIB else f"{size / 1024:g} KiB"


def image_findings(
    profile: dict[str, Any], tested: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """What is slow with one image, and whether the hardware test explains it."""
    names = nodes(profile)
    speeds = [card.get("gemm_tflops") for card in profile.get("compute") or []]
    found = _low("compute", names, speeds, CARD_TOLERANCE, "TFLOPS")
    found += _slow_pairs(profile, names)
    known = faults(tested) if tested else []
    covered = set(nodes(tested)) if tested else set()
    for row in found:
        why = [
            fault
            for fault in known
            if fault["kind"] in CAUSES[row["kind"]]
            and set(fault["nodes"]) & set(row["nodes"])
        ]
        if why:
            row["cause"], note = (
                "hardware",
                "硬件测试也查出这张卡有问题，不是镜像造成的",
            )
        elif set(row["nodes"]) <= covered:
            row["cause"], note = "image", "硬件测试正常，问题在镜像的软件"
        else:
            row["cause"], note = "unknown", "还没有做硬件测试，分不清是镜像还是硬件"
        row["text"] += f"。{note}"

    def software(kind, text):
        row = {"kind": kind, "nodes": [], "cause": "image", "text": text}
        found.append(row)

    # More data can not take less time on any link.
    for cards, points in (
        (profile.get("collectives") or {}).get("all_reduce") or {}
    ).items():
        for (size, spent), (larger, less) in zip(points, points[1:]):
            if spent > 1.2 * less:
                software(
                    "rccl_step",
                    f"{cards} 卡 all-reduce：{_bytes(size)} 要 {spent:.0f} us，"
                    f"比 {_bytes(larger)} 的 {less:.0f} us 还慢。"
                    "数据更少却更慢，是镜像里 RCCL 的问题，不是链路",
                )
    plain = pair_gb_s(tested) if tested else {}
    used = nodes(tested) if tested else []
    direct = {frozenset((used[i], used[j])): v for (i, j), v in plain.items()}
    shares = [
        value / direct[frozenset((names[i], names[j]))]
        for (i, j), value in pair_gb_s(profile).items()
        if profile.get("pairs") and direct.get(frozenset((names[i], names[j])))
    ]
    if shares and median(shares) < RCCL_SHARE:
        software(
            "rccl_share",
            f"RCCL 只用到链路实测带宽的 {median(shares):.0%}，硬件拷贝正常，问题在镜像的软件",
        )
    return found


def ring_gb_s(profile: dict[str, Any], devices: list[str]) -> float | None:
    """The best a ring over these cards can do: every card needs two neighbours."""
    wanted = {device.rsplit("/", 1)[-1] for device in devices}
    cards = {i for i, node in enumerate(nodes(profile)) if node in wanted}
    pairs = {k: v for k, v in pair_gb_s(profile).items() if set(k) <= cards}
    speeds = [sorted(_of(i, pairs)) for i in cards]
    if len(cards) < 2 or len(cards) != len(wanted) or not all(speeds):
        return None
    return min(row[-2:][0] for row in speeds)


def same_links(profile: dict[str, Any], first: int, second: int) -> bool:
    """Whether the probe's groups of that many cards have equally fast links; if not,
    their times differ for another reason than the number of cards."""
    names = nodes(profile)
    speeds = [ring_gb_s(profile, names[:count]) for count in (first, second)]
    return not all(speeds) or min(speeds) >= LINK_TOLERANCE * max(speeds)


def group_delay_us(
    profile: dict[str, Any], op: str, size: float, groups: list[list[str]]
) -> float:
    """Extra time of a collective in the slowest of these groups of cards, compared
    with the first cards of the machine, on which the probe timed groups this large."""
    if not groups or op not in comm_model.PRIMITIVES:
        return 0.0
    count = len(groups[0])
    timed = ring_gb_s(profile, nodes(profile)[:count])
    rings = [ring_gb_s(profile, group) for group in groups]
    if not timed or not all(rings):
        return 0.0
    sent = comm_model.PRIMITIVES[op][0](count) * size
    return sent * (1 / min(rings) - 1 / timed) / 1e3


def slow_link_us(profile: dict[str, Any], size: float, devices: list[str]) -> float:
    """Extra time of one all-reduce on these cards, compared with cards that all have
    the usual link speed of this machine."""
    ring = ring_gb_s(profile, devices)
    if not ring:
        return 0.0
    usual = _usual(pair_gb_s(profile))[1]
    if ring >= LINK_TOLERANCE * usual:
        return 0.0
    sent = comm_model.PRIMITIVES["all_reduce"][0](len(devices)) * size
    return sent * (1 / ring - 1 / usual) / 1e3


def of_run(
    profile: dict[str, Any], devices: list[str], size: float | None, count: float
) -> dict[str, Any]:
    """What the measurement says about the cards of one run; size (bytes) and count of
    the all-reduces per output token give the cost of a slow link."""
    wanted = {device.rsplit("/", 1)[-1] for device in devices}
    paths = profile.get("rccl") or profile
    cost = slow_link_us(paths, size, devices) * count / 1000 if size else None
    return {
        "measured": profile.get("measured"),
        "slow_link_ms": cost,
        "faults": [row for row in faults(profile) if set(row["nodes"]) <= wanted],
    }
