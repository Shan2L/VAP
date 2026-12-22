"""Find exact Triton code objects embedded in vLLM AOT worker caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
from pathlib import Path


def inspect_variants(cache: Path, kernel: str, models: list[Path]) -> dict:
    """Treat model files as opaque bytes. Never load serialized Python objects."""
    kernel = kernel.removesuffix(".kd")
    if not kernel.isidentifier() or not models:
        raise ValueError("Expected a Triton function identifier and worker caches")
    objects = {}
    for path in sorted(cache.glob("*/" + kernel + ".hsaco")):
        if path.is_symlink() or not path.is_file():
            continue
        if path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Unexpected code object size")
        blob = path.read_bytes()
        if not blob.startswith(b"\x7fELF"):
            raise ValueError("Invalid code object")
        digest = hashlib.sha256(blob).hexdigest()
        objects[digest] = blob
    if not objects:
        raise ValueError("No matching Triton code objects")
    workers = []
    for model in models:
        if not model.is_file() or model.stat().st_size == 0:
            raise ValueError("Expected a nonempty AOT model")
        with (
            model.open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            found = [digest for digest, blob in objects.items() if data.find(blob) >= 0]
        workers.append(
            dict(
                worker=model.parent.name,
                file=model.name,
                embedded=found,
                status=(
                    "unique" if len(found) == 1 else "ambiguous" if found else "missing"
                ),
            )
        )
    return dict(
        kernel=kernel,
        compiled_objects=len(objects),
        workers=workers,
        note="Exact bytes in a cache are build evidence only. Verify runtime selection independently.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triton-cache", required=True, type=Path)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        result = inspect_variants(args.triton_cache, args.kernel, args.models)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
