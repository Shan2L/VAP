"""Streaming Chrome Trace JSON readers."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

STREAM_CHUNK_SIZE = 1024 * 1024


@contextmanager
def open_trace_text(path: str | Path) -> Iterator[TextIO]:
    trace_path = Path(path)
    if trace_path.name.endswith(".json.gz"):
        with gzip.open(trace_path, "rt", encoding="utf-8") as trace_file:
            yield trace_file
    elif trace_path.suffix == ".json":
        with trace_path.open(
            "r",
            encoding="utf-8",
            buffering=STREAM_CHUNK_SIZE,
        ) as trace_file:
            yield trace_file
    else:
        raise ValueError(f"Unsupported trace format: {trace_path}")


def iter_trace_events(path: str | Path, metadata: dict | None = None) -> Iterator[dict]:
    """Stream top-level traceEvents and retain rank metadata regardless of field order."""
    decoder = json.JSONDecoder()
    with open_trace_text(path) as source:
        buffer = ""
        pos = 0

        def refill() -> bool:
            nonlocal buffer, pos
            chunk = source.read(STREAM_CHUNK_SIZE)
            buffer = buffer[pos:] + chunk
            pos = 0
            return bool(chunk)

        def peek() -> str:
            nonlocal pos
            while True:
                while pos < len(buffer) and buffer[pos] in " \t\n\r":
                    pos += 1
                if pos < len(buffer):
                    return buffer[pos]
                if not refill():
                    return ""

        def take(char: str) -> None:
            nonlocal pos
            if peek() != char:
                raise ValueError(f"Expected {char!r} while reading trace {path}")
            pos += 1

        def value():
            nonlocal pos
            peek()
            while True:
                try:
                    item, end = decoder.raw_decode(buffer, pos)
                except json.JSONDecodeError as error:
                    if not refill():
                        raise ValueError(f"Invalid trace JSON: {path}") from error
                    continue
                if isinstance(item, (int, float)) and (
                    end == len(buffer) or buffer[end] in ".eE"
                ):
                    if not refill():
                        raise ValueError(f"Incomplete trace JSON: {path}")
                    continue
                pos = end
                return item

        take("{")
        found = False
        first = True
        while peek() != "}":
            if not first:
                take(",")
            first = False
            key = value()
            if not isinstance(key, str):
                raise ValueError(f"Invalid trace key: {path}")
            take(":")
            if key != "traceEvents":
                field = value()
                if metadata is not None and key in (
                    "distributedInfo",
                    "baseTimeNanoseconds",
                ):
                    metadata[key] = field
                del field
                continue
            if found:
                raise ValueError(f"Duplicate traceEvents array: {path}")
            found = True
            take("[")
            first_event = True
            while peek() != "]":
                if not first_event:
                    take(",")
                first_event = False
                event = value()
                if isinstance(event, dict):
                    yield event
            take("]")
        take("}")
        if not found or peek():
            raise ValueError(f"Invalid trace or missing traceEvents array: {path}")
