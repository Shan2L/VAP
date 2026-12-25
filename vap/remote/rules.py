"""Whether the vLLM of an image still works the way the forecast assumes.

Runs inside the image and only reads the source. Each rule of the forecast rests on a few
functions; their text without comments and layout is hashed. To support a new version,
read what changed in the functions it reports and add their hashes here if they still do
the same.
"""

import ast
import hashlib
from pathlib import Path

_MOE = "model_executor/layers/fused_moe/"
SOURCES = {
    # Which layers are split, and what they exchange after every layer.
    "tp": {
        "model_executor/layers/linear.py": (
            "ColumnParallelLinear.forward",
            "RowParallelLinear.forward",
        ),
        _MOE
        + "runner/moe_runner.py": (
            "MoERunner._maybe_reduce_routed_output_before_transform",
            "MoERunner._maybe_reduce_shared_expert_output",
            "MoERunner._maybe_reduce_final_output",
        ),
        "distributed/device_communicators/cuda_communicator.py": (
            "CudaCommunicator.all_reduce",
        ),
    },
    # How layers and requests are spread over the pipeline.
    "pp": {
        "distributed/utils.py": ("get_pp_indices",),
        "v1/engine/core.py": ("EngineCore.step_with_batch_queue",),
        "v1/core/sched/scheduler.py": ("Scheduler.schedule",),
    },
    # How replicas keep in step.
    "dp": {
        "v1/engine/core.py": (
            "DPEngineCoreProc.run_busy_loop",
            "EngineCore.execute_dummy_batch",
        ),
        "v1/worker/dp_utils.py": (
            "coordinate_batch_across_dp",
            "_synchronize_dp_ranks",
        ),
    },
    # Which tokens the cards of an expert layer send each other.
    "experts": {
        _MOE
        + "runner/moe_runner.py": (
            "MoERunner._maybe_dispatch",
            "MoERunner._maybe_combine",
        ),
        _MOE
        + "prepare_finalize/naive_dp_ep.py": (
            "MoEPrepareAndFinalizeNaiveDPEPModular",
            "MoEPrepareAndFinalizeNaiveDPEPMonolithic",
        ),
        "distributed/device_communicators/all2all.py": ("AgRsAll2AllManager",),
    },
}
# First vLLM 0.32.1.dev0+g5df63a720, on which the rules were worked out. A second hash is
# 0.35.0, read and found to do the same. Its pipeline functions are left out on purpose:
# they cap the tokens of a batch and admit requests while waiting.
KNOWN = {
    "ColumnParallelLinear.forward": ("d6b54c3c", "394d8bb7"),
    "RowParallelLinear.forward": ("6d129f93", "bfc5c2c8"),
    "MoERunner._maybe_reduce_routed_output_before_transform": ("0cc3ac0f",),
    "MoERunner._maybe_reduce_shared_expert_output": ("f533fc74",),
    "MoERunner._maybe_reduce_final_output": ("0ba4a3c7",),
    "CudaCommunicator.all_reduce": ("56cd0eec",),
    "get_pp_indices": ("3193ad55", "70b20844"),
    "EngineCore.step_with_batch_queue": ("8965aaa9",),
    "Scheduler.schedule": ("028689af",),
    "DPEngineCoreProc.run_busy_loop": ("2bafeef2", "f2cf9e1b"),
    "EngineCore.execute_dummy_batch": ("45e8a194",),
    "coordinate_batch_across_dp": ("f0542da8",),
    "_synchronize_dp_ranks": ("af4a77ad",),
    "MoERunner._maybe_dispatch": ("39cb67e3", "47a2b924"),
    "MoERunner._maybe_combine": ("23359ea6",),
    "MoEPrepareAndFinalizeNaiveDPEPModular": ("77575e62", "2ebc2886"),
    "MoEPrepareAndFinalizeNaiveDPEPMonolithic": ("209631da", "5333959d"),
    "AgRsAll2AllManager": ("b5f022aa",),
}


def _find(body, path):
    name, _, rest = path.partition(".")
    kinds = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    # Overloads share a name; the last one is the implementation.
    found = [node for node in body if isinstance(node, kinds) and node.name == name]
    if not found:
        return None
    return _find(found[-1].body, rest) if rest else found[-1]


def _text(node):
    for part in ast.walk(node):
        body = getattr(part, "body", None)
        first = body[0] if isinstance(body, list) and body else None
        value = first.value if isinstance(first, ast.Expr) else None
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            body[0] = ast.Pass()
    return ast.unparse(node)


def fingerprints(root):
    """The hash of every function the rules rest on, None if it is gone."""
    found = {}
    for files in SOURCES.values():
        for file, names in files.items():
            try:
                body = ast.parse((Path(root) / file).read_text(encoding="utf-8")).body
            except (OSError, ValueError, SyntaxError):
                body = []
            for name in names:
                node = _find(body, name)
                text = node and _text(node)
                found[name] = text and hashlib.sha256(text.encode()).hexdigest()[:8]
    return found


def changed(found, wanted):
    """Which of these rules rest on code nobody has read, or None without a check."""
    if not found:
        return None
    unread = {name for name, known in KNOWN.items() if found.get(name) not in known}
    return [
        rule
        for rule in wanted
        if any(unread & set(names) for names in SOURCES[rule].values())
    ]
