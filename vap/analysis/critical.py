"""Conditional GPU paths in one representative step. No global device clock required."""

from collections import defaultdict
from graphlib import CycleError, TopologicalSorter

MAX_EVENTS = 50000
MAX_JOINS = 2048
MAX_NAMES = 4096
NOTE = (
    "Representative step only. Rank-local step starts coincide. Stream order and gaps stay fixed. "
    "Matched TP collectives finish together after the last arrival plus the shortest duration. "
    "Other streams are independent. CPU, missing dependencies and the step tail are outside this model."
)


def _us(value):
    return round(value, 6)


def _solve(nodes, edges):
    """Compress each serial stream stretch to one edge. Parallel edges must survive."""
    deps = {i: set() for i in range(len(nodes))}
    for edge in edges:
        deps[edge["dst"]].add(edge["src"])
    order = list(TopologicalSorter(deps).static_order())
    for i in order:
        node = nodes[i]
        latest = 0.0
        for j in node["incoming"]:
            edge = edges[j]
            edge["arrival"] = _us(nodes[edge["src"]]["finish"] + edge["cost"])
            latest = max(latest, edge["arrival"])
        node["finish"] = _us(latest + node["transfer"])
        for j in node["incoming"]:
            edge = edges[j]
            edge["wait"] = _us(latest - edge["arrival"])
    nodes[-1]["slack"] = 0.0
    for i in reversed(order):
        for j in nodes[i]["incoming"]:
            edge = edges[j]
            edge["slack"] = _us(nodes[i]["slack"] + edge["wait"])
            last = nodes[edge["src"]]
            last["slack"] = min(last.get("slack", float("inf")), edge["slack"])
    return order


def _evidence(nodes, edges, observed):
    """Compare the model to duration spreads. Neither quantity measures arrival directly."""
    worst = 0.0
    agreements = 0
    highlights = []
    for node in nodes[1:-1]:
        incoming = [edges[i] for i in node["incoming"]]
        error = max(
            abs(e["wait"] - (e["duration"] - node["transfer"])) for e in incoming
        )
        node["wait_difference_us"] = _us(error)
        worst = max(worst, error)
        leaders = [e for e in incoming if not e["wait"]]
        if any(e["duration"] == node["transfer"] for e in leaders):
            agreements += 1
        if node["slack"] == 0:
            late = leaders[0]
            early = max(incoming, key=lambda e: e["wait"])
            if early["wait"] > 0:
                highlights.append(
                    dict(
                        ordinal=node["ordinal"],
                        op=node["op"],
                        role=node["role"],
                        last_ranks=[e["rank"] for e in leaders],
                        first_rank=early["rank"],
                        last_event_id=late["comm"],
                        first_event_id=early["comm"],
                        wait_us=early["wait"],
                        wait_difference_us=node["wait_difference_us"],
                        inferred=node["inferred"],
                    )
                )
    highlights.sort(key=lambda x: -x["wait_us"])
    return dict(
        end_difference_us=_us(nodes[-1]["finish"] - observed),
        max_wait_difference_us=_us(worst),
        min_duration_agreements=agreements,
        highlights=highlights[:3],
    )


def report(timeline):
    """Concise summary for offline reports and review."""
    m = brief(timeline)
    if not m:
        return []
    if m.get("unavailable"):
        return ["Representative GPU path unavailable (" + m["unavailable"] + ")."]
    if "end_difference_us" not in m:
        return []
    lines = [
        f"Representative GPU path, {m['events']} events and {m['joins']} joins "
        f"({m['inferred']} inferred). Modeled endpoint {m['model_us']:.2f} us, "
        f"last included GPU event {m['observed_gpu_us']:.2f} us. "
        f"Difference {m['end_difference_us']:+.2f} us. Excluded events {m['skipped']}."
    ]
    for h in m["highlights"]:
        lines.append(
            f"{h['op']} #{h['ordinal']}, last ranks {h['last_ranks']}, "
            f"R{h['first_rank']} waits {h['wait_us']:.2f} us in the model. "
            f"Maximum divergence from the duration proxy {h['wait_difference_us']:.2f} us."
        )
    return lines + [m["note"]]


def build(group, ranks, matches):
    """Use only source event IDs. Each segment ends at a TP join or at the GPU sink."""
    count = sum(len(s.kernels) for s in group)
    if count > MAX_EVENTS or len(matches) > MAX_JOINS:
        return dict(unavailable="limit")
    lanes = defaultdict(list)
    steps = {r.rank: s for r, s in zip(ranks, group, strict=True)}
    eligible = set()
    dropped = 0
    observed = 0.0
    for r, s in steps.items():
        for k in s.kernels:
            if (
                k.duration <= 0
                or k.stream is None
                or k.event_id is None
                or k.start < s.start
                or k.end > s.end
            ):
                dropped += 1
                continue
            lanes[r, k.stream].append(k)
            eligible.add(id(k))
            observed = max(observed, k.end - s.start)
    if not lanes:
        return dict(unavailable="no_stream")
    nodes = [dict(incoming=[], transfer=0.0)]
    joins = {}
    for row in matches:
        pairs = row["members"]
        if (
            row["dim"] != "tp"
            or row["op"] not in ("all_reduce", "all_gather", "reduce_scatter")
            or len(pairs) < 2
            or any(id(k) not in eligible for _, k in pairs)
        ):
            continue
        for _, k in pairs:
            joins[id(k)] = len(nodes)
        nodes.append(
            dict(
                incoming=[],
                transfer=_us(min(k.duration for _, k in pairs)),
                ordinal=row["ordinal"],
                role=row.get("role"),
                op=row["op"],
                inferred=any(not k.group for _, k in pairs),
            )
        )
    sink = len(nodes)
    nodes.append(dict(incoming=[], transfer=0.0))
    edges = []
    names = {}
    opaque = 0
    for (rank, stream), kernels in lanes.items():
        src = 0
        last = origin = steps[rank].start
        events = []
        for k in kernels:
            if k.start < last:
                return dict(unavailable="overlap")
            if id(k) in joins:
                dst = joins[id(k)]
                nodes[dst]["incoming"].append(len(edges))
                edges.append(
                    dict(
                        rank=rank,
                        stream=stream,
                        src=src,
                        dst=dst,
                        cost=_us(k.start - origin),
                        events=events,
                        comm=k.event_id,
                        duration=_us(k.duration),
                        gap=_us(k.start - last),
                    )
                )
                origin = k.end
                src = dst
                events = []
            else:
                opaque += int(k.kind == "comm")
                key = names.setdefault(k.name, len(names))
                if len(names) > MAX_NAMES:
                    return dict(unavailable="limit")
                # [source ID, name index, kind, duration, gap to prior event]
                events.append(
                    [k.event_id, key, k.kind, _us(k.duration), _us(k.start - last)]
                )
            last = k.end
        nodes[sink]["incoming"].append(len(edges))
        edges.append(
            dict(
                rank=rank,
                stream=stream,
                src=src,
                dst=sink,
                cost=_us(last - origin),
                events=events,
            )
        )
    try:
        order = _solve(nodes, edges)
    except CycleError:
        return dict(unavailable="cycle")
    return dict(
        order=order,
        nodes=nodes,
        edges=edges,
        names=[n[:512] for n in names],
        summary=dict(
            note=NOTE,
            **_evidence(nodes, edges, observed),
            events=count - dropped,
            skipped=dropped,
            fixed_comm=opaque,
            joins=sink - 1,
            inferred=sum(bool(n.get("inferred")) for n in nodes),
            model_us=nodes[sink]["finish"],
            observed_gpu_us=_us(observed),
            critical_segments=sum(e["slack"] == 0 for e in edges),
        ),
    )


def brief(timeline):
    graph = (timeline or {}).get("critical", {})
    return graph.get("summary", graph)


def waterfall(left, right):
    """Use the raw B-A difference even in scaling mode. Never subtract the ideal here."""
    bars = [
        dict(
            key=k,
            a=round(left.get(k, 0), 3),
            b=round(right.get(k, 0), 3),
            delta=round(right.get(k, 0) - left.get(k, 0), 3),
        )
        for k in sorted(set(left) | set(right))
    ]
    delta = round(sum(right.values()) - sum(left.values()), 3)
    return dict(
        delta=delta,
        items=sorted(bars, key=lambda b: -abs(b["delta"])),
        residual=round(delta - sum(b["delta"] for b in bars), 3),
    )
