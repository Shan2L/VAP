"""Render the same computed decisions for humans and automation."""

from __future__ import annotations

import json
import math
import re
from html import escape
from pathlib import Path

STYLE = """
:root{color-scheme:light;font:16px/1.55 system-ui,sans-serif;color:#193046;background:#f2f5f7}
body{max-width:1160px;margin:24px auto;padding:0 20px}
header,section{border-radius:12px;margin:18px 0;padding:22px 26px;background:white;box-shadow:0 2px 8px #17354a0a}
header{background:#112e42;color:white;border-top:5px solid #eb6352}
h1,h2,h3,p{margin:0 0 12px}h1{font-size:26px}h2{font-size:20px}h3{font-size:16px;margin-top:18px}
small,summary{font-size:14px;color:#496072}small{display:block;margin:9px 0}
b{color:#046856}summary{cursor:pointer}div{overflow-x:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:8px;text-align:right;border-bottom:1px solid #e1e9ed;font-size:14px}
th{background:#eff4f6}th:first-child,td:first-child{text-align:left}
tr.best{background:#e0f5ed}details{padding:10px 0}li{margin:8px 0}
@media print{section,header{box-shadow:none;background:white;color:black}body{background:white;padding:0}table{white-space:normal}th,td{padding:3px;font-size:10px}}
"""


def clean(value):
    return re.sub(r"[\r\n|]+", " ", str(value))


def fmt(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "n/a"


def percent(value):
    return fmt(value * 100) + "%" if value is not None else "n/a"


def verdict(g):
    return {
        "met": f"Fewest eligible GPUs: TP{g['min_tp']}",
        "unmet": "No eligible configuration met the goal",
        "descriptive": "No goal supplied. Descriptive results only.",
        "insufficient_data": "No comparable configurations",
    }[g["status"]]


def html_table(headers, rows, best=None):
    parts = ["<div><table><thead><tr>"]
    parts.extend(f"<th>{escape(h)}</th>" for h in headers)
    parts.append("</tr></thead><tbody>")
    for cells in rows:
        parts.append('<tr class="best">' if cells[0] == best else "<tr>")
        parts.extend(f"<td>{escape(str(c))}</td>" for c in cells)
        parts.append("</tr>")
    return "".join(parts) + "</tbody></table></div>"


def render(result):
    goal = result["goal"]
    target = (
        f"TTFT ≤ {goal['ttft_s']:g} s and TPOT ≤ {goal['tpot_ms']:g} ms on at least "
        f"{percent(goal['attainment'])} of requests in every repeat."
        if goal
        else "No service goal specified."
    )
    headline = f"{result['timed_runs']} timed runs / {result['requests']:,} requests / {len(result['groups'])} workloads"
    title = "VAP multi-GPU scaling"
    html = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{title}</title><style>{STYLE}</style><body><header>VAP / TP ANALYSIS<h1>{title}</h1>{headline}<p>{target}</p></header>",
    ]
    md = [f"# {title}", "", headline, "", target, ""]
    note = (
        "Rates are repeat means. P95 is the worst repeat. Frontier maximizes output tokens/s/GPU "
        "and minimizes TTFT P95 within one workload. Joint pass rates are computed per request. "
        "Required TTFT is the smallest limit that passes at the specified TPOT and attainment, rounded up to 0.01 s. "
        "GPU selection covers measured TP layouts only, with no minimum throughput constraint."
    )
    html.append(f"<small>{note}</small>")
    md.extend([note, ""])
    if result["issues"]:
        html.append("<section><h2>Input issues</h2>")
        md.extend(["## Input issues", ""])
        for issue in result["issues"]:
            text = clean(issue["id"] + " / " + issue["reason"])
            html.append(f"<p>{escape(text)}</p>")
            md.append("- " + text)
        html.append("</section>")
    for index, g in enumerate(result["groups"], 1):
        w = g["workload"]
        heading = clean(
            f"{index}. {w['model']} / C{w['concurrency']} / {w['hardware']}"
        )
        subtitle = clean(
            f"Input {w['input_tokens']} / Output {w['output_tokens']} tokens · {w['requests']} requests per repeat · rate {w['rate']} · dtype {w['dtype']} · revision {w['revision']}"
        )
        html.append(
            f"<section><h2>{escape(heading)}</h2><small>{escape(subtitle)}</small><p><b>{verdict(g)}</b></p>"
        )
        md.extend(["", f"## {heading}", "", subtitle, "", verdict(g), ""])
        headers = [
            "Layout",
            "tok/s",
            "tok/s/GPU",
            "Efficiency",
            "TTFT P95 s",
            "TPOT P95 ms",
            "Min pass",
            "Required TTFT s",
            "Pass req/s/GPU",
            "Frontier",
        ]
        overview = []
        traces = []
        runs = []
        notes = []
        for r in g["configurations"]:
            name = f"TP{r['tp']}"
            minimum = (
                min((run["attainment"] for run in r["runs"]), default=None)
                if r["passed"] is not None
                else None
            )
            overview.append(
                [
                    name,
                    fmt(r["output_tps"], 1),
                    fmt(r["per_gpu"], 1),
                    percent(r.get("efficiency")),
                    fmt(r.get("ttft_p95_s")),
                    fmt(r.get("tpot_p95_ms")),
                    percent(minimum),
                    (
                        (
                            "infeasible"
                            if r["required_ttft_s"] is None
                            else fmt(math.ceil(r["required_ttft_s"] * 100) / 100)
                        )
                        if "required_ttft_s" in r
                        else "n/a"
                    ),
                    fmt(r.get("goodput_per_gpu"), 4),
                    {True: "yes", False: "no", None: "excluded"}[r["frontier"]],
                ]
            )
            notes.extend(f"{name} excluded: {s}" for s in r["blocked"])
            for t in r["decode"]:
                traces.append(
                    [
                        t["id"],
                        name,
                        t["steps"],
                        fmt(t["active"], 1),
                        fmt(t["step_ms"]),
                        fmt(t["attention_ms"]),
                        fmt(t["exposed_ms"]),
                        fmt(t["idle_ms"]),
                    ]
                )
            for run in r["runs"]:
                runs.append(
                    [
                        run["id"],
                        name,
                        fmt(run["output_tps"]),
                        run.get("hits", "n/a"),
                        percent(run.get("attainment")),
                        run["kv_tokens"] or "n/a",
                        (
                            f"{run['pressure']}/{run['samples']}"
                            if run["samples"]
                            else "n/a"
                        ),
                        " / ".join(run["warnings"]),
                    ]
                )
        html.append(html_table(headers, overview, f"TP{g['min_tp']}"))
        md.extend(
            [
                " | ".join(headers),
                " | ".join(["---"] * len(headers)),
                *[" | ".join(row) for row in overview],
                "",
            ]
        )
        for c in g["comparisons"]:
            base, target_tp = c["base_tp"], c["target_tp"]
            desc = f"TP{base} → TP{target_tp}: {c['speedup']:.3f}×, {c['above_linear_tps']:+.1f} tok/s vs linear. "
            if "decode_delta_ms" in c:
                desc += f"Decode reference {c['decode_reference_ms']:.2f} ms/step, observed difference {sum(c['decode_delta_ms'].values()):+.2f} ms. "
            notes.append(desc + " ".join(c["findings"]))
        if notes:
            html.append(
                "<ul>" + "".join(f"<li>{escape(t)}</li>" for t in notes) + "</ul>"
            )
            md.extend("- " + clean(t) for t in notes)
        if traces:
            html.append("<h3>Independent decode windows · ms per step</h3>")
            html.append(
                html_table(
                    [
                        "Source",
                        "Layout",
                        "Steps",
                        "Seq/step",
                        "Total",
                        "Attention",
                        "Exposed comm",
                        "Idle",
                    ],
                    traces,
                )
            )
        html.append("<details><summary>Run evidence and warnings</summary>")
        html.append(
            html_table(
                [
                    "Source",
                    "Layout",
                    "tok/s",
                    "Pass count",
                    "Pass rate",
                    "KV tokens",
                    "Pressure",
                    "Warnings",
                ],
                runs,
            )
        )
        html.append(
            "<small>Pressure counts samples with waiting requests and ≥90% KV use in the estimated timing window. Sampling can miss short events. This is not proof of causality.</small></details></section>"
        )
        warning_count = sum(
            bool(run["warnings"]) for r in g["configurations"] for run in r["runs"]
        )
        if warning_count:
            md.append(
                f"- {warning_count} run(s) have warnings. See scaling.json for details."
            )
    return "\n".join(html) + "</body></html>\n", "\n".join(md) + "\n"


def write_report(result, out: Path):
    html, markdown = render(result)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (
        ("scaling.json", payload + "\n"),
        ("index.html", html),
        ("summary.md", markdown),
    ):
        (out / name).write_text(text, encoding="utf-8")
