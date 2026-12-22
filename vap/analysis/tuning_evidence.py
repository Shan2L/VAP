"""Bind a bounded, numeric cache inventory to a particular trace set."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from statistics import fmean

from vap.analysis import attribution, autotune
from vap.analysis.trace_identity import trace_signature, trace_version

MAX_BYTES = 8 * 1024 * 1024
FILE = "autotune.json"


def validate_workers(rows):
    if not isinstance(rows, list) or len(rows) > 1024:
        raise ValueError("Invalid worker count")
    result = []
    for row in rows:
        if not isinstance(row, dict) or any(
            type(row.get(k)) is not int or not 0 <= row[k] < 2**20
            for k in ("dp", "rank")
        ):
            raise ValueError("Invalid worker identity")
        kernels = row.get("kernels")
        if not isinstance(kernels, dict) or len(kernels) > 4096:
            raise ValueError("Invalid kernel inventory")
        clean = {}
        for name, items in kernels.items():
            if (
                not autotune.NAME.fullmatch(name)
                or not isinstance(items, list)
                or not 1 <= len(items) <= 512
            ):
                raise ValueError("Invalid kernel record")
            clean[name] = [autotune._clean(item) for item in items]
        result.append(dict(dp=row["dp"], rank=row["rank"], kernels=clean))
    return result


def persist(profile_dir, rows):
    if not rows or Path(profile_dir).is_symlink():
        return
    profile = Path(profile_dir).resolve()
    files, _ = attribution.select_trace_files(profile)
    if not files or not all(p.resolve().is_relative_to(profile) for p in files):
        return
    data = json.dumps(
        dict(
            schema=1,
            version=trace_version(trace_signature(files)),
            workers=validate_workers(rows),
        ),
        separators=(",", ":"),
    )
    if len(data) > MAX_BYTES:
        raise ValueError("Oversize tuning snapshot")
    with tempfile.NamedTemporaryFile(
        dir=profile.parent, mode="w", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(profile.parent / FILE)


def read(run, signature):
    path = run / FILE
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
            return []
        data = json.loads(path.read_bytes())
        if (
            not isinstance(data, dict)
            or data.get("schema") != 1
            or data.get("version") != trace_version(signature)
        ):
            return []
        return validate_workers(data.get("workers"))
    except (ValueError, TypeError, OSError, RecursionError):
        return []


def summary(run, signature, full=False):
    rows = read(run, signature)
    if not rows:
        return None
    report = autotune.summarize(rows)
    findings = report["findings"]
    report["count"] = len(findings)
    if not full:
        report["findings"] = [
            {k: f[k] for k in ("kernel", "dp", "changed", "status")}
            for f in findings[:6]
        ]
    return report


def kernel_report(run, signature, name, ranks, topology):
    return _report(read(run, signature), name, ranks, topology)


def _report(rows, name, ranks, topology):
    name = name.removesuffix(".kd")
    if not autotune.NAME.fullmatch(name):
        return None
    if not rows:
        return None
    # A local rank may recur in another DP replica. Do not silently join it.
    if (topology or {}).get("dp", 1) > 1 or any(r["dp"] != 0 for r in rows):
        return dict(status="replica_unresolved", members=[], changed=[], kernel=name)
    return autotune.compare(rows, name, ranks)


def association(row, report):
    """Descriptive rank means only. A cache candidate is not a dispatch identity."""
    if not report:
        return dict(status="trace_only")
    by_rank = dict(row["rank_mean_us"])
    peers = report["members"]
    if (
        len(by_rank) < 2
        or len(peers) != len(by_rank)
        or {p["rank"] for p in peers} != set(by_rank)
        or any(p["source"] != "linked" or not p.get("params") for p in peers)
        or len({tuple(sorted(p["params"])) for p in peers}) != 1
    ):
        return dict(status="unresolved")
    groups = {}
    for p in peers:
        key = tuple(sorted(p["params"].items()))
        groups.setdefault(key, []).append(p["rank"])
    if len(groups) == 1:
        return dict(status="same_settings")
    values = [
        dict(
            params=dict(key),
            ranks=ranks,
            mean_us=round(fmean(by_rank[r] for r in ranks), 3),
        )
        for key, ranks in groups.items()
    ]
    values.sort(key=lambda x: x["mean_us"])
    return dict(
        status="different_settings",
        changed=report["changed"],
        groups=values,
        spread_us=round(values[-1]["mean_us"] - values[0]["mean_us"], 3),
    )


def refresh_impact(run, result):
    # Check again on a cache hit. A sidecar can disappear or change independently.
    meta = result["meta"]
    workers = read(run, meta["trace_signature"])
    for phase in result.get("phases", {}).values():
        for row in phase.get("diagnostics", {}).get("impact", {}).get("items", []):
            report = _report(
                workers, row["kernel"], row["members"], meta.get("topology")
            )
            row["tuning"] = association(row, report)
