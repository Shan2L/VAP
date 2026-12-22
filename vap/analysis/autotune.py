"""Read-only vLLM AOT cache inventory. Also runs as a stdlib-only container probe."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pickletools
import re
from collections import defaultdict
from pathlib import Path

# Collect numeric tuning knobs only, never paths, kernel source or serialized code.
FIELDS = (
    "XBLOCK",
    "YBLOCK",
    "ZBLOCK",
    "RBLOCK",
    "R0_BLOCK",
    "R1_BLOCK",
    "num_warps",
    "num_stages",
    "waves_per_eu",
)
WORKER = re.compile(r"rank_(\d+)_(\d+)")
NAME = re.compile(r"triton_[a-zA-Z0-9_]{1,240}")
LIMIT = 256 * 1024 * 1024


def _knobs(obj):
    return {
        k: obj[k] for k in FIELDS if type(obj.get(k)) is int and 0 <= obj[k] < 2**31
    }


def _best(build):
    records = defaultdict(list)
    root = build / "inductor_cache"
    if root.is_symlink():
        return records
    for i, path in enumerate(root.glob("*/*.best_config")):
        if i >= 16384:
            raise ValueError("Too many tuning records")
        if (
            path.parent.is_symlink()
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > 65536
        ):
            continue
        try:
            item = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if isinstance(item, dict) and isinstance(item.get("triton_cache_hash"), str):
            records[item["triton_cache_hash"]].append(_knobs(item))
    return records


def _cache_key(meta):
    return base64.b32encode(bytes.fromhex(meta["hash"])).decode().rstrip("=")


def _artifacts(data, depth=0):
    # vLLM nests binary cache archives. Inspect literal opcode arguments only.
    # No constructors, reducers or import hooks from the pickle are executed.
    if depth > 6:
        raise ValueError("Too many nested cache archives")
    key = filename = None
    metadata = {}
    objects = defaultdict(set)
    for _, value, _ in pickletools.genops(data):
        if isinstance(value, str):
            filename = value if len(value) < 260 else None
            if filename and re.fullmatch(r"[A-Z2-7]{52}", filename):
                key = filename
        elif isinstance(value, bytes):
            if value.startswith((b"\x80\x04", b"\x80\x05")) and b".hsaco" in value:
                yield from _artifacts(value, depth + 1)
                key = None
            elif key and filename and filename.endswith(".json"):
                name = filename[:-5]
                if NAME.fullmatch(name) and len(value) <= 65536:
                    doc = json.loads(value)
                    if (
                        isinstance(doc, dict)
                        and doc.get("name") == name
                        and isinstance(doc.get("hash"), str)
                        and re.fullmatch("[0-9a-f]{64}", doc["hash"])
                        and _cache_key(doc) == key
                    ):
                        metadata[key, name] = doc
            elif (
                key
                and filename
                and filename.endswith(".hsaco")
                and value.startswith(b"\x7fELF")
            ):
                name = filename[:-6]
                if NAME.fullmatch(name):
                    objects[key, name].add(hashlib.sha256(value).hexdigest())
            filename = None
    # The order of the .json and .hsaco entries varies across builds.
    for ident, doc in metadata.items():
        for digest in sorted(objects[ident]):
            yield doc, digest


def _worker(path, best):
    before = path.stat()
    if not 0 < before.st_size <= LIMIT:
        raise ValueError("Unsupported model cache size")
    seen = defaultdict(dict)
    with path.open("rb") as f:
        data = f.read(LIMIT + 1)
    if len(data) != before.st_size or path.stat().st_mtime_ns != before.st_mtime_ns:
        raise ValueError("Cache changed during scan")
    for meta, digest in _artifacts(data):
        key = _cache_key(meta)
        candidates = best.get(key, [])
        params = _knobs(meta)
        state = "metadata_only"
        if candidates:
            match = candidates[0]
            if any(p != match for p in candidates) or any(
                k in params and params[k] != v for k, v in match.items()
            ):
                state = "conflict"
            elif match:
                params.update(match)
                state = "linked"
        seen[meta["name"]][(key, digest)] = dict(
            sha256=digest, params=params, source=state
        )
    return {k: list(v.values()) for k, v in seen.items()}


def inventory(build: Path, since_ns: int = 0):
    """Read a specified build or only caches written since deployment on this node."""
    if not build.is_dir() or build.is_symlink():
        raise ValueError("Invalid build directory")
    best = _best(build)
    rows = []
    for model in sorted(build.glob("rank_*_*/model")):
        match = WORKER.fullmatch(model.parent.name)
        if (
            not match
            or model.is_symlink()
            or model.parent.is_symlink()
            or not model.is_file()
        ):
            continue
        if model.stat().st_mtime_ns < since_ns:
            continue
        rank, dp = map(int, match.groups())
        rows.append(dict(rank=rank, dp=dp, kernels=_worker(model, best)))
    return rows


def discover(since_ns):
    root = Path(
        os.environ.get("VLLM_CACHE_ROOT")
        or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "vllm"
    )
    base = root / "torch_compile_cache" / "torch_aot_compile"
    rows = []
    for build in base.glob("*"):
        if build.is_symlink() or not build.is_dir():
            continue
        if not any(
            not p.is_symlink()
            and not p.parent.is_symlink()
            and p.stat().st_mtime_ns >= since_ns
            for p in build.glob("rank_*_*/model")
        ):
            continue
        rows.extend(inventory(build, since_ns))
    return rows


def _clean(item):
    if not isinstance(item, dict) or not isinstance(item.get("params"), dict):
        raise ValueError("Malformed variant")
    if item.get("source") not in (
        "metadata_only",
        "linked",
        "conflict",
    ) or not re.fullmatch("[0-9a-f]{64}", str(item.get("sha256", ""))):
        raise ValueError("Invalid build evidence")
    return dict(
        sha256=item["sha256"], params=_knobs(item["params"]), source=item["source"]
    )


def compare(rows, name, ranks, dp=0):
    """Compare only peers with a single candidate. Never pick among builds."""
    members = []
    for r in sorted(set(ranks)):
        matches = [x for x in rows if x["rank"] == r and x["dp"] == dp]
        choices = matches[0]["kernels"].get(name, []) if len(matches) == 1 else []
        if len(matches) > 1 or len(choices) > 1:
            members.append(dict(rank=r, source="ambiguous"))
        elif not choices:
            members.append(dict(rank=r, source="missing"))
        else:
            members.append(dict(rank=r, **_clean(choices[0])))
    good = [m for m in members if m["source"] in ("linked", "metadata_only")]
    changed = [
        k for k in FIELDS if len({m["params"][k] for m in good if k in m["params"]}) > 1
    ]
    variants = len({m["sha256"] for m in good})
    if changed:
        status = "different"
    elif len(good) != len(members) or len(good) < 2:
        status = "incomplete"
    elif variants > 1:
        status = "binary_only"
    elif any(m["source"] != "linked" for m in good) or any(
        m["params"] != good[0]["params"] for m in good
    ):
        status = "incomplete"
    else:
        status = "consistent"
    return dict(
        kernel=name,
        dp=dp,
        status=status,
        changed=changed,
        variants=variants,
        matched=len(good),
        members=members,
    )


def summarize(rows):
    reports = []
    for dp in sorted({r["dp"] for r in rows}):
        group = [r for r in rows if r["dp"] == dp]
        names = sorted(
            {k for row in group for k in row["kernels"] if NAME.fullmatch(k)}
        )
        for name in names:
            reports.append(compare(group, name, [r["rank"] for r in group], dp))
    return dict(
        workers=len(rows),
        checked=len(reports),
        incomplete=sum(r["status"] == "incomplete" for r in reports),
        findings=[r for r in reports if r["status"] in ("different", "binary_only")],
        scope="AOT cache only. Same name does not imply identical shapes, launch or runtime selection.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--build",
        type=Path,
        help="AOT directory containing rank_*_*/model and inductor_cache",
    )
    source.add_argument("--collect-since", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--kernel", help="Inspect one Triton kernel including coverage")
    args = parser.parse_args()
    if args.build:
        rows = inventory(args.build)
        if args.kernel:
            name = args.kernel.removesuffix(".kd")
            if not NAME.fullmatch(name):
                parser.error("Expected a Triton kernel name")
            result = [
                compare(rows, name, [r["rank"] for r in rows if r["dp"] == dp], dp)
                for dp in sorted({r["dp"] for r in rows})
            ]
        else:
            result = summarize(rows)
        print(json.dumps(result, indent=2))
    else:
        data = json.dumps(discover(args.collect_since), separators=(",", ":"))
        if len(data) > 4 * 1024 * 1024:
            raise ValueError("Inventory too large")
        print(data)


if __name__ == "__main__":
    main()
