import argparse
import collections
import glob
import json
import logging
import os
import shlex
import shutil
import signal
import socket
import subprocess
import time
from datetime import datetime

import docker
import requests
from docker.types import Mount, Ulimit

from config import VAPConfig
from runtime_paths import (
    APP_DIR,
    VAP_BIN_DIR,
    VAP_LOGS_DIR,
    VAP_PERFETTO_HOME,
    VAP_VENV_DIR,
    ensure_vap_home,
)
from trace_fusion import fuse_traces
from validation import PERFETTO_PORT, find_busy_gpus, validate_config_or_raise

logger = logging.getLogger("VAP")


def build_container_mounts(config: VAPConfig, log_path: str) -> list[Mount]:
    mounts: list[Mount] = []
    if config.container_cfg.mounts:
        for m in config.container_cfg.mounts:
            mounts.append(
                Mount(target=m.target, source=m.source, type=m.type or "bind")
            )
    mounts.extend(
        [
            Mount(
                target="/tmp/vap/models",
                source=config.model_cfg.model_path,
                type="bind",
            ),
            Mount(target="/app/VAP/log", source=log_path, type="bind"),
            Mount(
                target="/app/VAP/log/vllm-profile",
                source=os.path.join(log_path, "vllm-profile"),
                type="bind",
            ),
        ]
    )
    return mounts


def load_config(config_path: str):
    with open(config_path, "r") as f:
        config_json = json.load(f)
    config = VAPConfig.model_validate(config_json)
    warnings = validate_config_or_raise(config)
    logger.info(
        "Config loaded: model=%s docker_image=%s vllm=%s:%s",
        config.model_cfg.model_name,
        config.docker_image,
        config.vllm_host,
        config.vllm_port,
    )
    for warning in warnings:
        logger.warning(
            "Config security warning [%s]: %s", warning["path"], warning["message"]
        )
    return config


def setup_logging(log_path: str, debug: bool = False) -> logging.Logger:
    log_file = os.path.join(log_path, "vap_log.txt")
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),  # Also log to terminal
        ],
        force=True,  # Python 3.8+: repeated calls replace the old config
    )
    return logging.getLogger("VAP")


def init_docker_client() -> docker.DockerClient:
    client = docker.from_env()
    return client


def is_port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def check_port_availability(config: VAPConfig):
    required_ports = {
        "vLLM": config.vllm_port,
        "TensorBoard": config.profiler_cfg.tensorboard_port,
    }
    for name, port in required_ports.items():
        if is_port_available(port):
            logger.info("%s port %s is available", name, port)
            continue
        logger.error("%s port %s is not available", name, port)
        raise RuntimeError(f"{name} port {port} is not available")

    if is_port_available(PERFETTO_PORT):
        logger.info("Perfetto Trace Processor port %s is available", PERFETTO_PORT)
    else:
        logger.warning(
            "Perfetto Trace Processor port %s is not available; "
            "profiling will continue and Perfetto visualization will be skipped",
            PERFETTO_PORT,
        )


def check_gpus_idle(config: VAPConfig) -> None:
    busy = find_busy_gpus(config.container_cfg.devices)
    if not busy:
        logger.info("Configured GPUs are idle")
        return
    detail = ", ".join(f"{node} {used / 2**30:.1f} GiB" for node, used in busy)
    logger.error("GPUs already in use (VRAM used): %s", detail)
    raise RuntimeError(
        f"GPUs already in use (VRAM used): {detail}; "
        "select idle devices in container_cfg.devices"
    )


def read_log_tail(path: str | None, lines: int = 30) -> str:
    if not path:
        return ""
    try:
        with open(path, encoding="utf-8", errors="replace") as log_file:
            tail = collections.deque(log_file, maxlen=lines)
    except OSError:
        return ""
    return f"\n--- tail of {path} ---\n" + "".join(tail)


def wait_for_vllm_ready(
    vllm_port: int,
    container: docker.models.containers.Container | None = None,
    deploy_log: str | None = None,
    timeout_sec: float = 1800,
    poll_interval_sec: float = 5,
):
    """Wait until vLLM /health returns 200.

    Port listening and server ready are different: vLLM may bind the port only
    after model load, torch.compile, and CUDA graph capture complete.
    """
    url = f"http://127.0.0.1:{vllm_port}/health"
    deadline = time.monotonic() + timeout_sec
    attempt = 0

    while time.monotonic() < deadline:
        attempt += 1
        if container is not None:
            container.reload()
            if container.status in ("exited", "dead"):
                raise RuntimeError(
                    f"vLLM container {container.status} before becoming ready"
                    f"{read_log_tail(deploy_log)}"
                )
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                logger.info("vLLM ready at %s (attempt %d)", url, attempt)
                return
            logger.info(
                "Waiting for vLLM: %s returned HTTP %d (attempt %d)",
                url,
                response.status_code,
                attempt,
            )
        except requests.exceptions.ConnectionError:
            logger.info(
                "Waiting for vLLM: port %d not accepting connections yet (attempt %d)",
                vllm_port,
                attempt,
            )
        except requests.exceptions.RequestException as exc:
            logger.info(
                "Waiting for vLLM: %s (attempt %d)",
                exc,
                attempt,
            )
        time.sleep(poll_interval_sec)

    raise TimeoutError(f"vLLM did not become ready at {url} within {timeout_sec:.0f}s")


def deploy_vllm_server(
    config: VAPConfig,
    log_path: str,
    docker_client: docker.DockerClient,
    full_image_name: str,
    date_str: str,
) -> docker.models.containers.Container:
    mounts = build_container_mounts(config, log_path)

    container_model_path = os.path.join("/tmp/vap/models", config.model_cfg.model_name)
    vllm_serve_argv = [
        "vllm",
        "serve",
        container_model_path,
        *config.vllm_deploy_args(),
    ]
    vllm_serve_cmd = (
        f"{shlex.join(vllm_serve_argv)} " f"> /app/VAP/log/vllm_deploy.log 2>&1"
    )
    logger.debug("VLLM deploy command: %s", vllm_serve_cmd)

    safe_model_name = config.model_cfg.model_name.replace("/", "_")
    container_name = f"vap_{safe_model_name}_{date_str}"

    devices = list(
        dict.fromkeys(["/dev/kfd"] + (config.container_cfg.devices or ["/dev/dri/"]))
    )
    os.makedirs(os.path.join(log_path, "vllm-profile"), exist_ok=True)

    container = docker_client.containers.run(
        image=full_image_name,
        name=container_name,
        ipc_mode="host",
        network_mode="host",
        cap_add=["SYS_ADMIN", "SYS_PTRACE"],
        devices=devices,
        ulimits=[
            Ulimit(name="memlock", soft=-1, hard=-1),
            Ulimit(name="nofile", soft=65535, hard=65535),
        ],
        group_add=["video"],
        security_opt=["seccomp=unconfined"],
        mounts=mounts,
        environment=config.container_cfg.env_vars or {},
        entrypoint=[],
        command=["/bin/bash", "-c", vllm_serve_cmd],
        detach=True,
        remove=False,
    )
    logger.info("Started vLLM container %s (%s)", container_name, container.id)
    return container


def profile_bench_seed(bench_cfg: dict) -> int:
    # A different seed keeps the profiled run from reusing the timed run's prefix cache.
    return int(bench_cfg.get("--seed") or 0) + 1


def timed_bench_args(config: VAPConfig) -> list[str]:
    args = dict(config.vllm_bench_cfg)
    args.setdefault("--save-result", None)
    args.setdefault("--save-detailed", None)
    args.setdefault("--result-dir", "/app/VAP/log")
    args.setdefault("--result-filename", "vllm_bench.json")
    return config.build_cli_args(args)


def profile_bench_args(config: VAPConfig) -> list[str]:
    result_flags = {
        "--save-result",
        "--save-detailed",
        "--result-dir",
        "--result-filename",
    }
    args = {k: v for k, v in config.vllm_bench_cfg.items() if k not in result_flags}
    args["--seed"] = profile_bench_seed(config.vllm_bench_cfg)
    return config.build_cli_args(args)


def run_bench(
    container: docker.models.containers.Container, args: list[str], log_name: str
) -> None:
    cmd = (
        f"{shlex.join(['vllm', 'bench', 'serve', *args])} "
        f"2>&1 | tee /app/VAP/log/{log_name}; exit ${{PIPESTATUS[0]}}"
    )
    logger.debug("Benchmark command: %s", cmd)
    exit_code, output = container.exec_run(["/bin/bash", "-c", cmd], demux=True)
    stdout, stderr = output
    if exit_code != 0:
        msg = (stderr or stdout or b"").decode(errors="replace")
        logger.error("Benchmark failed (exit %s): %s", exit_code, msg)
        raise RuntimeError(f"vllm bench failed with exit code {exit_code}")


def bench_and_profile(
    config: VAPConfig,
    container: docker.models.containers.Container,
) -> None:
    """Time the workload without the profiler, then profile a second run.

    Stopping the torch profiler pauses the engine while it exports the trace
    (seconds with CUDA graphs, minutes in eager mode), so metrics measured
    during a profiled run are not trustworthy.
    """
    if container is None:
        raise ValueError("container is required to run vllm bench inside docker")

    run_bench(container, timed_bench_args(config), "vllm_bench.log")
    logger.info("Timed benchmark finished (profiler off)")

    start_profile_url = f"http://{config.vllm_host}:{config.vllm_port}/start_profile"
    stop_profile_url = f"http://{config.vllm_host}:{config.vllm_port}/stop_profile"

    profile_started = False
    try:
        start_response = requests.post(start_profile_url, timeout=10)
        start_response.raise_for_status()
        profile_started = True
        run_bench(container, profile_bench_args(config), "vllm_bench_profile.log")
    finally:
        if profile_started:
            try:
                stop_response = requests.post(stop_profile_url, timeout=10)
                stop_response.raise_for_status()
            except requests.exceptions.RequestException as exc:
                logger.warning("Failed to stop vLLM profiler cleanly: %s", exc)
    logger.info("Profiled benchmark finished")


def terminate_process(process: subprocess.Popen | None, timeout_sec: float = 5.0):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def write_visualization_pids(
    log_dir: str, processes: dict[str, subprocess.Popen | None]
) -> None:
    payload = {
        name: process.pid
        for name, process in processes.items()
        if process is not None and process.poll() is None
    }
    path = os.path.join(log_dir, "visualization_pids.json")
    with open(path, "w", encoding="utf-8") as pid_file:
        json.dump(payload, pid_file, indent=2)
        pid_file.write("\n")


def collect_pytorch_trace_files(profile_dir: str) -> list[str]:
    patterns = ("*.pt.trace.json.gz", "*.trace.json.gz", "*.trace.json")
    traces: list[str] = []
    for pattern in patterns:
        traces.extend(glob.glob(os.path.join(profile_dir, pattern)))
    traces = [
        trace for trace in traces if "merged_trace" not in os.path.basename(trace)
    ]
    return sorted(dict.fromkeys(traces))


def safe_filename_part(value: str) -> str:
    return "".join(
        ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value
    ).strip("_")


def merged_trace_output_file(profile_dir: str, config: VAPConfig) -> str:
    run_stamp = os.path.basename(os.path.dirname(profile_dir.rstrip(os.sep)))
    model_name = safe_filename_part(config.model_cfg.model_name.replace("/", "_"))
    prefix = "-".join(part for part in (run_stamp, model_name) if part)
    return os.path.join(profile_dir, f"{prefix}-merged_trace.json")


def merge_pytorch_traces_for_perfetto(
    profile_dir: str, config: VAPConfig
) -> str | None:
    trace_files = collect_pytorch_trace_files(profile_dir)
    if not trace_files:
        return None
    if len(trace_files) == 1:
        logger.info(
            "Only one PyTorch trace found; Perfetto will load %s", trace_files[0]
        )
        return trace_files[0]

    output_file = merged_trace_output_file(profile_dir, config)
    try:
        logger.info("Merging %d PyTorch traces", len(trace_files))
        merged_trace = fuse_traces(trace_files, output_file)
        logger.info("Merged Perfetto trace has been saved to: %s", merged_trace)
        return merged_trace
    except Exception as exc:
        logger.warning("Trace fusion failed: %s", exc)
        logger.warning("Perfetto will fall back to the first trace: %s", trace_files[0])
        return trace_files[0]


def find_perfetto_trace(profile_dir: str, config: VAPConfig) -> str | None:
    merged_or_single_trace = merge_pytorch_traces_for_perfetto(profile_dir, config)
    if merged_or_single_trace:
        return merged_or_single_trace

    pftrace_files = sorted(glob.glob(os.path.join(profile_dir, "*.pftrace")))
    if pftrace_files:
        return pftrace_files[0]
    return None


def find_trace_processor(app_dir: str) -> str | None:
    candidates = [
        str(VAP_BIN_DIR / "trace_processor"),
        os.path.join(app_dir, "bin", "trace_processor"),
        os.path.join(app_dir, "trace_processor"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def find_tensorboard_command(app_dir: str) -> list[str] | None:
    env_tensorboard = os.getenv("VAP_TENSORBOARD")
    if env_tensorboard:
        return [env_tensorboard]

    candidate_bins = [
        VAP_VENV_DIR / "bin" / "tensorboard",
        APP_DIR / ".venv" / "bin" / "tensorboard",
    ]
    for candidate in candidate_bins:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return [str(candidate)]

    candidate_pythons = [
        VAP_VENV_DIR / "bin" / "python",
        APP_DIR / ".venv" / "bin" / "python",
    ]
    for candidate in candidate_pythons:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return [str(candidate), "-m", "tensorboard.main"]

    path_tensorboard = shutil.which("tensorboard")
    if path_tensorboard:
        return [path_tensorboard]

    return None


def warn_if_process_exited(
    process: subprocess.Popen, name: str, delay_sec: float = 0.8
):
    time.sleep(delay_sec)
    exit_code = process.poll()
    if exit_code is not None:
        logger.warning("%s exited immediately with code %s", name, exit_code)


def visualize_profile(config: VAPConfig, log_dir: str, visualization_host: str):
    app_dir = str(APP_DIR)
    profile_dir = os.path.join(log_dir, "vllm-profile")
    tensorboard_base_cmd = find_tensorboard_command(app_dir)
    tensorboard_cmd = (
        [
            *tensorboard_base_cmd,
            "--logdir",
            profile_dir,
            "--host",
            visualization_host,
            "--port",
            str(config.profiler_cfg.tensorboard_port),
            "--path_prefix",
            "/tensorboard",
        ]
        if tensorboard_base_cmd
        else None
    )

    tensorboard_process = None
    perfetto_process = None
    try:
        if tensorboard_cmd is None:
            logger.warning(
                "TensorBoard is not available; checked VAP_TENSORBOARD, %s, %s, and PATH",
                VAP_VENV_DIR / "bin" / "tensorboard",
                APP_DIR / ".venv" / "bin" / "tensorboard",
            )
        else:
            if not is_port_available(config.profiler_cfg.tensorboard_port):
                raise RuntimeError(
                    f"TensorBoard port {config.profiler_cfg.tensorboard_port} is not available"
                )
            tensorboard_process = subprocess.Popen(tensorboard_cmd)
    except FileNotFoundError:
        logger.warning("TensorBoard command is not available; skip visualization")
    else:
        if tensorboard_process is not None:
            logger.info(
                "TensorBoard started with pid %s on port %s",
                tensorboard_process.pid,
                config.profiler_cfg.tensorboard_port,
            )
            warn_if_process_exited(tensorboard_process, "TensorBoard")

    trace_path = find_perfetto_trace(profile_dir, config)
    trace_processor = find_trace_processor(app_dir)
    if trace_path is None:
        logger.warning("No Perfetto-compatible trace found under %s", profile_dir)
    elif trace_processor is None:
        logger.warning("trace_processor is not available; skip Perfetto visualization")
    elif not is_port_available(PERFETTO_PORT):
        logger.warning(
            "Perfetto Trace Processor port %s is not available; "
            "skip Perfetto visualization",
            PERFETTO_PORT,
        )
    else:
        perfetto_home = str(VAP_PERFETTO_HOME)
        os.makedirs(perfetto_home, exist_ok=True)
        perfetto_env = os.environ.copy()
        perfetto_env["HOME"] = perfetto_home
        perfetto_cmd = [
            trace_processor,
            "--httpd",
            "--http-ip-address",
            visualization_host,
            "--http-port",
            str(PERFETTO_PORT),
            trace_path,
        ]
        try:
            perfetto_process = subprocess.Popen(perfetto_cmd, env=perfetto_env)
        except FileNotFoundError:
            logger.warning(
                "%s is not available; skip Perfetto visualization", trace_processor
            )
        else:
            logger.info(
                "Perfetto Trace Processor started with pid %s on port %s for %s",
                perfetto_process.pid,
                PERFETTO_PORT,
                trace_path,
            )
            warn_if_process_exited(perfetto_process, "Perfetto Trace Processor")

    processes = [
        process for process in (tensorboard_process, perfetto_process) if process
    ]
    write_visualization_pids(
        log_dir,
        {"tensorboard": tensorboard_process, "perfetto": perfetto_process},
    )
    if not processes:
        return

    try:
        while any(process.poll() is None for process in processes):
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Stopping visualization services...")
        raise
    finally:
        for process in processes:
            terminate_process(process)
        write_visualization_pids(log_dir, {})


def clean(log_dir: str):
    target = os.path.abspath(log_dir)
    logs_root = os.path.abspath(str(VAP_LOGS_DIR))
    if target != logs_root:
        raise ValueError(f"Refusing to clean non-VAP logs directory: {target}")
    if os.path.isdir(target):
        shutil.rmtree(target)
        print(f"Removed {target}")
    else:
        print(f"{target} does not exist; nothing to clean")


def register_signal_handler(container: docker.models.containers.Container):
    def signal_handler(signum, frame):
        logger.info(f"Signal {signum} received. Cleaning up...")
        if container is not None:
            container.stop()
            container.remove()
        exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


def run(args, log_dir: str):
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, date_str)
    os.makedirs(log_path, mode=0o700, exist_ok=True)
    os.chmod(log_path, 0o700)
    run_config_copy = os.path.join(log_path, "config.json")
    shutil.copy2(args.config, run_config_copy)
    os.chmod(run_config_copy, 0o600)
    container = None

    logger = setup_logging(
        log_path, debug=True if os.getenv("VAP_DEBUG") == "1" else False
    )
    docker_client = init_docker_client()
    config = load_config(args.config)

    logger.info("VAP started")

    # Distributed execution is not implemented yet. Keep the config visible so
    # users can prepare it, but run the supported local workflow for now.
    if config.distributed_cfg is not None:
        logger.warning(
            "distributed_cfg is present but distributed execution is not "
            "supported yet; continuing with a local run"
        )

    # 1. resource validation
    # 1.2. port availability
    check_port_availability(config)
    # 1.3. model weight availability
    if not os.path.exists(config.model_path):
        logger.error(f"Model weight {config.model_path} is not available")
        raise Exception(f"Model weight {config.model_path} is not available")
    logger.info(f"Model weight {config.model_path} is available")

    # 1.4. image availability
    try:
        docker_client.images.get(config.docker_image)
    except docker.errors.ImageNotFound:
        logger.error("Docker image %s is not available", config.docker_image)
        raise
    logger.info("Docker image %s is available", config.docker_image)

    # 1.5. GPUs not occupied by other processes
    check_gpus_idle(config)

    try:
        # 2. vllm server deployment
        container = deploy_vllm_server(
            config, log_path, docker_client, config.docker_image, date_str
        )
        register_signal_handler(container)
        wait_for_vllm_ready(
            config.vllm_port,
            container,
            os.path.join(log_path, "vllm_deploy.log"),
        )

        # 3. benchmark and profile
        bench_and_profile(config, container)

    except Exception as e:
        logger.error(f"Error: {e}")
        raise
    finally:
        if container is not None:
            container.stop()
            container.remove()

    # 4. print profile result path
    logger.info(
        f"Profile archive has been saved to: {os.path.join(log_path, 'vllm-profile')}"
    )
    # 5. visualization
    visualize_profile(config, log_path, args.visualization_host)


def main(argv: list[str] | None = None) -> None:
    ensure_vap_home()
    argparser = argparse.ArgumentParser()
    subparsers = argparser.add_subparsers(dest="command")
    run_parser = subparsers.add_parser("run", help="Run VAP")
    subparsers.add_parser("clean", help="Clean VAP")
    run_parser.add_argument("--config", type=str, default="example-config.json")
    run_parser.add_argument("--visualization-host", default="127.0.0.1")
    args = argparser.parse_args(argv)

    log_dir = str(VAP_LOGS_DIR)

    if args.command == "run":
        run(args, log_dir)
    elif args.command == "clean":
        clean(log_dir)
    else:
        argparser.print_help()
        exit(1)


if __name__ == "__main__":
    main()
