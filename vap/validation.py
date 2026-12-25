from __future__ import annotations

import json
import math
import posixpath
import re
import subprocess
from pathlib import Path
from typing import Any

from .config import (
    PARALLEL_SIZE_ALIASES,
    TORCH_PROFILER_DIR,
    VAPConfig,
    expand_run_name,
    is_legacy_distributed_cfg,
)

SHELL_UNSAFE_PATTERN = re.compile(r"[\n\r;&|`$<>]")
ENV_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_VISIBLE_DEVICE_COUNT = 8
PERFETTO_PORT = 9001
DRM_SYSFS_DIR = Path("/sys/class/drm")
# vLLM gives a negative value a meaning only for these.
MAY_BE_NEGATIVE = {
    "--custom-output-len",
    "--frequency-penalty",
    "--max-logprobs",
    "--max-model-len",
    "--presence-penalty",
    "--top-k",
}
MUST_BE_POSITIVE = {
    "--burstiness",
    "--gpu-memory-utilization",
    "--max-concurrency",
    "--max-num-batched-tokens",
    "--max-num-seqs",
    "--num-prompts",
    "--random-output-len",
    "--request-rate",
}
# An idle card reports well under 100 MiB of VRAM in use.
GPU_BUSY_VRAM_BYTES = 1 << 30


def gpu_render_nodes(
    devices: list[str] | None, inventory: dict | None = None
) -> list[str]:
    nodes: list[str] = []
    for device in devices or ["/dev/dri/"]:
        path = Path(device)
        if path == Path("/dev/dri"):
            nodes.extend(
                sorted(inventory)
                if inventory is not None
                else sorted(p.name for p in DRM_SYSFS_DIR.glob("renderD*"))
            )
        elif path.parent == Path("/dev/dri"):
            nodes.append(path.name)
    return list(dict.fromkeys(nodes))


def find_busy_gpus(
    devices: list[str] | None, hostname: str | None = None, ssh_key: str | None = None
) -> list[tuple[str, int]]:
    inventory = None
    if hostname:
        from vap.clock_probe.execution.host import run_ssh_python

        script = """
import json
from pathlib import Path
usage = {}
for node in Path('/sys/class/drm').glob('renderD*'):
    try:
        usage[node.name] = int((node / 'device/mem_info_vram_used').read_text())
    except (OSError, ValueError):
        usage[node.name] = None
print(json.dumps(usage))
"""
        try:
            inventory = json.loads(run_ssh_python(hostname, script, ssh_key=ssh_key))
            if not isinstance(inventory, dict):
                raise ValueError("invalid GPU inventory")
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Cannot verify GPU usage on {hostname}: {exc}") from exc
    nodes = gpu_render_nodes(devices, inventory)
    if not nodes:
        raise RuntimeError(f"No GPU render nodes found on {hostname or 'local'}")
    busy: list[tuple[str, int]] = []
    for node in nodes:
        try:
            used = (
                inventory.get(node)
                if inventory is not None
                else int(
                    (DRM_SYSFS_DIR / node / "device" / "mem_info_vram_used").read_text()
                )
            )
            if type(used) is not int or used < 0:
                raise ValueError("invalid VRAM reading")
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot verify GPU usage on {hostname or 'local'}:{node}"
            ) from exc
        if used > GPU_BUSY_VRAM_BYTES:
            busy.append((node, used))
    return busy


def validate_config_payload(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        config = VAPConfig.model_validate(payload)
        errors = validate_runtime_config(config)
        warnings = (
            build_legacy_config_warnings(payload)
            + build_security_warnings(config)
            + build_profiler_warnings(config)
        )
        if errors:
            return {
                "valid": False,
                "message": "Config validation failed.",
                "errors": errors,
                "warnings": warnings,
            }
        return {
            "valid": True,
            "message": "Config is valid and can be used for a VAP run.",
            "summary": build_config_summary(config),
            "warnings": warnings,
        }
    except Exception as exc:
        return {
            "valid": False,
            "message": "Config validation failed.",
            "errors": format_validation_error(exc),
            "warnings": [],
        }


def validate_config_or_raise(config: VAPConfig) -> list[dict[str, str]]:
    errors = validate_runtime_config(config)
    if errors:
        message = "; ".join(
            f"{item.get('path', 'root')}: {item.get('message', item)}"
            for item in errors
        )
        raise ValueError(f"Config validation failed: {message}")
    return build_security_warnings(config)


def validate_runtime_config(config: VAPConfig) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    deploy_host = config.vllm_deploy_cfg.get("--host")
    bench_host = config.vllm_bench_cfg.get("--host")
    deploy_port = config.vllm_deploy_cfg.get("--port")
    bench_port = config.vllm_bench_cfg.get("--port")

    if config.profiler_cfg.torch_profiler_dir != TORCH_PROFILER_DIR:
        errors.append(
            {
                "path": "profiler_cfg.torch_profiler_dir",
                "message": (
                    "torch_profiler_dir is immutable and must remain "
                    f"{TORCH_PROFILER_DIR}"
                ),
            }
        )

    if deploy_host is None:
        errors.append(
            {"path": "vllm_deploy_cfg.--host", "message": "Missing vLLM deploy host"}
        )
    if bench_host is None:
        errors.append(
            {"path": "vllm_bench_cfg.--host", "message": "Missing vLLM benchmark host"}
        )
    if deploy_host is not None and bench_host is not None and deploy_host != bench_host:
        errors.append(
            {
                "path": "vllm_deploy_cfg.--host",
                "message": "Deploy host must match benchmark host",
            }
        )

    if deploy_port is None:
        errors.append(
            {"path": "vllm_deploy_cfg.--port", "message": "Missing vLLM deploy port"}
        )
    if bench_port is None:
        errors.append(
            {"path": "vllm_bench_cfg.--port", "message": "Missing vLLM benchmark port"}
        )
    if deploy_port is not None and bench_port is not None and deploy_port != bench_port:
        errors.append(
            {
                "path": "vllm_deploy_cfg.--port",
                "message": "Deploy port must match benchmark port",
            }
        )
    if deploy_port is not None and not is_valid_port(deploy_port):
        errors.append(
            {
                "path": "vllm_deploy_cfg.--port",
                "message": "Port must be an integer from 1 to 65535",
            }
        )

    profile = config.profiler_cfg
    if "--profile" in config.vllm_bench_cfg:
        errors.append(
            {
                "path": "vllm_bench_cfg.--profile",
                "message": "Use profiler_cfg.capture_mode instead of adding --profile to benchmark arguments.",
            }
        )
    if profile.enable and profile.capture_mode == "mixed":
        bench = config.vllm_bench_cfg
        prompts = profile.profile_num_prompts or _positive_int(
            bench, "--num-prompts", default=2
        )
        output = (
            _positive_int(bench, "--random-output-len", default=2)
            if bench.get("--dataset-name") == "random"
            else 2
        )
        if (
            min(prompts, output, _positive_int(bench, "--max-concurrency", default=2))
            < 2
        ):
            errors.append(
                {
                    "path": "profiler_cfg.capture_mode",
                    "message": "Mixed requires at least two prompts, concurrency >= 2 and output length >= 2.",
                }
            )
    if config.profiler_cfg.two_pass and not config.profiler_cfg.enable:
        errors.append(
            {
                "path": "profiler_cfg.two_pass",
                "message": "two_pass requires profiler_cfg.enable=true",
            }
        )

    if config.profiler_cfg.enable and not is_valid_port(
        config.profiler_cfg.tensorboard_port
    ):
        errors.append(
            {
                "path": "profiler_cfg.tensorboard_port",
                "message": "TensorBoard port must be an integer from 1 to 65535",
            }
        )

    clock_probe = config.clock_probe_cfg
    distributed = config.distributed_cfg
    if config.host is not None:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,252}", config.host):
            errors.append(
                {"path": "host", "message": "Use a host name or an SSH alias"}
            )
        if distributed is not None and distributed.enable:
            errors.append(
                {
                    "path": "distributed_cfg.enable",
                    "message": "Runs across several machines need host to be unset",
                }
            )
    if distributed is not None and distributed.enable:
        if not distributed.worker_nodes:
            errors.append(
                {
                    "path": "distributed_cfg.worker_nodes",
                    "message": "Distributed mode requires at least one worker",
                }
            )
        if len(set(distributed.worker_nodes)) != len(distributed.worker_nodes):
            errors.append(
                {
                    "path": "distributed_cfg.worker_nodes",
                    "message": "Worker nodes must be unique",
                }
            )
    if clock_probe.enabled and not (distributed and distributed.enable):
        errors.append(
            {
                "path": "clock_probe_cfg.enabled",
                "message": "Clock probing requires distributed_cfg.enable=true",
            }
        )
    local_vllm_port = (
        deploy_port
        if is_valid_port(deploy_port) and deploy_port == bench_port
        else None
    )
    errors.extend(validate_local_service_port_conflicts(config, local_vllm_port))
    try:
        config.parallel_world_size
    except (TypeError, ValueError) as exc:
        errors.append(
            {
                "path": "vllm_deploy_cfg.parallel_sizes",
                "message": str(exc),
            }
        )
    errors.extend(validate_tensor_parallel_devices(config))
    errors.extend(validate_risky_config(config))
    return errors


def validate_local_service_port_conflicts(
    config: VAPConfig,
    local_vllm_port: int | None,
) -> list[dict[str, str]]:
    ports = []
    if config.profiler_cfg.enable:
        ports.append(
            (
                "profiler_cfg.tensorboard_port",
                "TensorBoard port",
                config.profiler_cfg.tensorboard_port,
            )
        )
    distributed = config.distributed_cfg
    if distributed is not None and distributed.enable:
        ports.append(
            (
                "distributed_cfg.ray_port",
                "Ray head port",
                distributed.ray_port,
            )
        )
    if config.clock_probe_cfg.enabled:
        ports.append(
            (
                "clock_probe_cfg.port",
                "Clock probe port",
                config.clock_probe_cfg.port,
            )
        )
    if local_vllm_port is not None:
        ports.insert(
            0, ("vllm_deploy_cfg.--port", "vLLM service port", local_vllm_port)
        )

    errors: list[dict[str, str]] = []
    seen: dict[int, tuple[str, str]] = {}
    for path, name, port in ports:
        if not is_valid_port(port):
            continue
        if port in seen:
            previous_path, previous_name = seen[port]
            errors.append(
                {
                    "path": path,
                    "message": f"{name} conflicts with {previous_name}; both use local port {port}",
                }
            )
            errors.append(
                {
                    "path": previous_path,
                    "message": f"{previous_name} conflicts with {name}; both use local port {port}",
                }
            )
        else:
            seen[port] = (path, name)
    return errors


def validate_tensor_parallel_devices(config: VAPConfig) -> list[dict[str, str]]:
    tp_values = [
        config.vllm_deploy_cfg[key]
        for key in PARALLEL_SIZE_ALIASES["tensor"]
        if config.vllm_deploy_cfg.get(key) is not None
    ]
    if not tp_values:
        return []

    try:
        sizes = {int(value) for value in tp_values}
    except (TypeError, ValueError):
        return [
            {
                "path": "vllm_deploy_cfg.tensor_parallel_size",
                "message": "Tensor parallel size must be a positive integer",
            }
        ]
    if len(sizes) != 1:
        return []
    tensor_parallel_size = sizes.pop()

    if tensor_parallel_size < 1:
        return [
            {
                "path": "vllm_deploy_cfg.tensor_parallel_size",
                "message": "Tensor parallel size must be a positive integer",
            }
        ]

    devices = config.container_cfg.devices or []
    visible_device_count = len(devices) if devices else DEFAULT_VISIBLE_DEVICE_COUNT
    if tensor_parallel_size > visible_device_count:
        return [
            {
                "path": "vllm_deploy_cfg.tensor_parallel_size",
                "message": (
                    f"Tensor parallel size {tensor_parallel_size} exceeds visible GPU device count "
                    f"{visible_device_count}. Empty devices means all "
                    f"{DEFAULT_VISIBLE_DEVICE_COUNT} GPUs are visible."
                ),
            }
        ]
    return []


def validate_risky_config(config: VAPConfig) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []

    model_name = config.model_cfg.model_name
    if posixpath.isabs(model_name) or ".." in Path(model_name).parts:
        errors.append(
            {
                "path": "model_cfg.model_name",
                "message": "Model name cannot be an absolute path or contain '..'",
            }
        )
    if has_shell_unsafe_chars(model_name):
        errors.append(
            {
                "path": "model_cfg.model_name",
                "message": "Model name contains shell-unsafe characters",
            }
        )

    image = config.docker_image
    if has_shell_unsafe_chars(image) or any(ch.isspace() for ch in image):
        errors.append(
            {
                "path": "container_cfg.image_name",
                "message": "Docker image name or tag cannot contain whitespace or shell-unsafe characters",
            }
        )

    for cfg_name, cfg in (
        ("vllm_deploy_cfg", config.vllm_deploy_cfg),
        ("vllm_bench_cfg", config.vllm_bench_cfg),
        ("profiler_cfg", config.build_profiler_cli_args_dict()),
    ):
        errors.extend(validate_cli_args(cfg_name, cfg))

    for key, value in (config.container_cfg.env_vars or {}).items():
        if not ENV_KEY_PATTERN.match(key):
            errors.append(
                {
                    "path": f"container_cfg.env_vars.{key}",
                    "message": "Environment variable keys can only contain letters, digits, and underscores, and cannot start with a digit",
                }
            )
        if has_shell_unsafe_chars(value):
            errors.append(
                {
                    "path": f"container_cfg.env_vars.{key}",
                    "message": "Environment variable value contains newlines or shell-unsafe characters",
                }
            )

    for index, mount in enumerate(config.container_cfg.mounts or []):
        if not posixpath.isabs(mount.source):
            errors.append(
                {
                    "path": f"container_cfg.mounts.{index}.source",
                    "message": "Host mount source must be an absolute path",
                }
            )
        if not posixpath.isabs(mount.target):
            errors.append(
                {
                    "path": f"container_cfg.mounts.{index}.target",
                    "message": "Container mount target must be an absolute path",
                }
            )
        if has_shell_unsafe_chars(mount.source) or has_shell_unsafe_chars(mount.target):
            errors.append(
                {
                    "path": f"container_cfg.mounts.{index}",
                    "message": "Mount path contains shell-unsafe characters",
                }
            )

    for index, device in enumerate(config.container_cfg.devices or []):
        if not posixpath.isabs(device):
            errors.append(
                {
                    "path": f"container_cfg.devices.{index}",
                    "message": "Device path must be an absolute path",
                }
            )
        if has_shell_unsafe_chars(device):
            errors.append(
                {
                    "path": f"container_cfg.devices.{index}",
                    "message": "Device path contains shell-unsafe characters",
                }
            )

    return errors


def value_fault(name: str, value: Any) -> str:
    """Why this number can never work. vLLM itself accepts many of them silently."""
    if value is None or isinstance(value, bool):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    name = name.replace("_", "-")
    if math.isnan(number):
        return "要填数字"
    if name in MUST_BE_POSITIVE and number <= 0:
        return "必须大于 0"
    if number < 0 and (name not in MAY_BE_NEGATIVE):
        return "不能是负数"
    if name == "--max-model-len" and number <= 0 and number != -1:
        return "必须大于 0，或填 -1 自动选择"
    return ""


def validate_cli_args(cfg_name: str, cfg: dict[str, Any]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for key, value in cfg.items():
        if fault := value_fault(key, value):
            errors.append({"path": f"{cfg_name}.{key}", "message": fault})
        if not key.startswith("-"):
            errors.append(
                {
                    "path": f"{cfg_name}.{key}",
                    "message": "CLI argument key must start with '-'",
                }
            )
        if has_shell_unsafe_chars(key) or any(ch.isspace() for ch in key):
            errors.append(
                {
                    "path": f"{cfg_name}.{key}",
                    "message": "CLI argument key cannot contain whitespace or shell-unsafe characters",
                }
            )
        if value is not None and isinstance(value, str):
            if has_shell_unsafe_chars(value):
                errors.append(
                    {
                        "path": f"{cfg_name}.{key}",
                        "message": "CLI argument value contains shell-unsafe characters",
                    }
                )
            if any(ch.isspace() for ch in value):
                errors.append(
                    {
                        "path": f"{cfg_name}.{key}",
                        "message": "CLI argument value does not currently support whitespace",
                    }
                )
    return errors


def build_security_warnings(config: VAPConfig) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    conflicting_services: list[str] = []
    if config.vllm_deploy_cfg.get("--port") == PERFETTO_PORT:
        conflicting_services.append("vLLM")
    if (
        config.profiler_cfg.enable
        and config.profiler_cfg.tensorboard_port == PERFETTO_PORT
    ):
        conflicting_services.append("TensorBoard")
    if conflicting_services:
        warnings.append(
            {
                "path": "perfetto.port",
                "message": (
                    f"Perfetto port {PERFETTO_PORT} conflicts with "
                    f"{' and '.join(conflicting_services)}; Perfetto visualization "
                    "will be skipped."
                ),
            }
        )
    if "--trust-remote-code" in config.vllm_deploy_cfg:
        warnings.append(
            {
                "path": "vllm_deploy_cfg.--trust-remote-code",
                "message": "--trust-remote-code is enabled; trust the model source.",
            }
        )
    warnings.append(
        {
            "path": "container_cfg.runtime",
            "message": "Host networking and elevated container permissions are enabled.",
        }
    )
    return warnings


def build_legacy_config_warnings(payload: dict[str, Any]) -> list[dict[str, str]]:
    if not is_legacy_distributed_cfg(payload.get("distributed_cfg")):
        return []
    return [
        {
            "path": "distributed_cfg",
            "message": (
                "distributed_cfg uses the old num_nodes/head_node format, which only "
                "ran on the local node. It is read as enable=false with the same "
                "ray_port and worker_nodes; save the config to store the new format "
                "and set enable=true to run on the workers."
            ),
        }
    ]


def _positive_int(cfg: dict[str, Any], *keys: str, default: int = 1) -> int:
    for key in keys:
        value = cfg.get(key)
        if isinstance(value, str) and value.isdigit():
            value = int(value)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return default


def estimated_engine_steps(config: VAPConfig) -> int | None:
    """Upper bound on engine steps of a random-dataset benchmark: every wave
    of max_concurrency requests decodes at most random_output_len tokens."""
    bench = config.vllm_bench_cfg
    if bench.get("--dataset-name") != "random":
        return None
    prompts = config.profiler_cfg.profile_num_prompts or _positive_int(
        bench, "--num-prompts", default=0
    )
    output_len = _positive_int(bench, "--random-output-len", default=0)
    if not prompts or not output_len:
        return None
    concurrency = min(
        _positive_int(bench, "--max-concurrency", default=prompts), prompts
    )
    return math.ceil(prompts / concurrency) * output_len


def build_profiler_warnings(config: VAPConfig) -> list[dict[str, str]]:
    if not config.profiler_cfg.enable:
        return []
    steps = estimated_engine_steps(config)
    if steps is None:
        return []
    delay = config.profiler_cfg.delay_iterations
    window = delay + config.profiler_cfg.max_iterations
    if delay >= steps:
        return [
            {
                "path": "profiler_cfg.delay_iterations",
                "message": (
                    f"delay_iterations ({delay}) is not below the at most ~{steps} engine "
                    "steps this benchmark runs, so the GPU profiler may never start and no "
                    "rank traces would be written. Lower delay_iterations or lengthen the "
                    "benchmark."
                ),
            }
        ]
    if config.profiler_cfg.max_iterations and window > steps:
        return [
            {
                "path": "profiler_cfg.max_iterations",
                "message": (
                    f"delay_iterations + max_iterations ({window}) exceeds the at most "
                    f"~{steps} engine steps of this benchmark; fewer steps than requested "
                    "will be captured."
                ),
            }
        ]
    return []


def has_shell_unsafe_chars(value: Any) -> bool:
    return isinstance(value, str) and bool(SHELL_UNSAFE_PATTERN.search(value))


def is_valid_port(port: Any) -> bool:
    return isinstance(port, int) and 1 <= port <= 65535


def format_validation_error(exc: Exception) -> list[dict[str, str]]:
    errors = getattr(exc, "errors", None)
    if callable(errors):
        return [
            {
                "path": ".".join(str(part) for part in item.get("loc", [])) or "root",
                "message": item.get("msg", str(exc)),
            }
            for item in errors()
        ]
    return [{"path": "root", "message": str(exc)}]


def build_config_summary(config: VAPConfig) -> dict[str, Any]:
    distributed = config.distributed_cfg
    return {
        "model": config.model_cfg.model_name,
        "run_dir_suffix": expand_run_name(config.model_dump()),
        "model_path": config.model_path,
        "docker_image": config.docker_image,
        "vllm_host": config.vllm_host,
        "vllm_port": config.vllm_port,
        "distributed": bool(distributed and distributed.enable),
        "profiler": config.profiler_cfg.enable,
        "node_count": (
            1 + len(distributed.worker_nodes)
            if distributed and distributed.enable
            else 1
        ),
    }
