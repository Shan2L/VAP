"""Runs inside the vLLM image, without a GPU: lists its options and checks argument lists."""

import argparse
import contextlib
import importlib
import inspect
import io
import json
import os
import pathlib
import sys

JOB = json.loads(__JOB__)  # noqa: F821
# vLLM reads the option texts from its sources only when help is asked for.
sys.argv = ["vllm", "--help"]

import torch  # noqa: E402
import vllm  # noqa: E402
from vllm.config.device import DeviceConfig  # noqa: E402

ROOT = pathlib.Path(vllm.__file__).parent


def _device(self, *_args, **_kwargs):
    self.device_type, self.device = "cuda", torch.device("cpu")


DeviceConfig.__post_init__ = _device


def find(text):
    """Import the vLLM module that defines `text`; it moves between versions."""
    for path in sorted(ROOT.rglob("*.py")):
        if text in path.read_text("utf-8", "ignore"):
            parts = path.relative_to(ROOT).with_suffix("").parts
            return importlib.import_module(".".join(("vllm", *parts)))
    raise LookupError(text)


def parsers():
    flexible = find("class FlexibleArgumentParser(").FlexibleArgumentParser
    serve = find("def make_arg_parser(").make_arg_parser(flexible())
    bench = argparse.ArgumentParser()
    module = importlib.import_module("vllm.benchmarks.serve")
    module.add_cli_args(bench)
    return {"vllm": serve, "bench": bench}


def kind(action):
    if action.nargs == 0 or isinstance(action, argparse.BooleanOptionalAction):
        return "switch"
    return action.type.__name__ if action.type in (int, float) else "text"


def plain(value):
    if value is argparse.SUPPRESS or value is None:
        return None
    if isinstance(value, float) and value - value != 0:
        return str(value)
    return value if isinstance(value, (bool, int, float, str)) else str(value)


def listing(parser):
    found = []
    for group in parser._action_groups:
        for action in group._group_actions:
            if not action.option_strings or isinstance(action, argparse._HelpAction):
                continue
            names = sorted(
                action.option_strings,
                key=lambda n: (
                    n.startswith("--no-") and kind(action) == "switch",
                    not n.startswith("--"),
                ),
            )
            # A switch that only exists as --no-x has no positive form to prefer.
            found.append(
                {
                    "name": names[0],
                    "names": names,
                    "group": group.title or "",
                    "kind": kind(action),
                    "off": kind(action) == "switch"
                    and any(n.startswith("--no-") for n in names[1:]),
                    "default": plain(action.default),
                    "choices": (
                        [str(c) for c in action.choices] if action.choices else None
                    ),
                    "help": " ".join((action.help or "").replace("%%", "%").split())[
                        :400
                    ],
                }
            )
    return found


def message(error):
    if callable(getattr(error, "errors", None)):
        with contextlib.suppress(Exception):
            first = error.errors()[0]
            where = ".".join(str(x) for x in first["loc"] if x)
            text = first["msg"].removeprefix("Value error, ")
            return f"{where}: {text}" if where else text
    return " ".join(str(error).split()) or type(error).__name__


def attempt(call):
    said = io.StringIO()
    try:
        with (
            contextlib.redirect_stderr(said),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return call(), None
    except SystemExit:
        last = (said.getvalue().strip().splitlines() or ["?"])[-1]
        return None, last.split("error: ", 1)[-1][:500]
    except Exception as error:
        return None, message(error)[:500]


@contextlib.contextmanager
def environment(values):
    before = dict(os.environ)
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(before)


def check(row, parser):
    """Return the failed step and its message, or None."""
    torch.cuda.device_count = lambda: row["cards"]
    with environment(row["env"]):
        # main() of the CLI fills the model from the positional argument.
        args, error = attempt(lambda: parser["vllm"].parse_args(row["vllm"]))
        if error:
            return ["vllm", error]
        _, error = attempt(lambda: parser["bench"].parse_args(row["bench"]))
        if error:
            return ["bench", error]
        args.model = JOB["model"]
        from vllm.engine.arg_utils import EngineArgs

        _, error = attempt(
            lambda: EngineArgs.from_cli_args(args).create_engine_config()
        )
        return ["config", error] if error else None


def main():
    parser = parsers()
    result = {
        "version": vllm.__version__,
        "errors": [check(r, parser) for r in JOB["rows"]],
    }
    if JOB["listing"]:
        result["options"] = {part: listing(p) for part, p in parser.items()}
    print("@@" + json.dumps(result), flush=True)


assert inspect.isclass(DeviceConfig)
main()
