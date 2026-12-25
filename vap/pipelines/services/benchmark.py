from __future__ import annotations

import logging
import shlex

from vap.config import VAPConfig
from vap.runners import DockerRunner

logger = logging.getLogger("VAP")

BENCH_LOG_PATH = "/app/VAP/log/vllm_bench.log"
WARMUP_LOG_PATH = "/app/VAP/log/vllm_bench_warmup.log"
WARM = "Warm-up finished"
PROFILE_BENCH_LOG_PATH = "/app/VAP/log/vllm_bench_profile.log"
RESULT_FLAGS = frozenset(
    {"--save-result", "--save-detailed", "--result-dir", "--result-filename"}
)


def profile_bench_seed(bench_cfg: dict) -> int:
    # A different seed keeps the profiled run from reusing the timed run's prefix cache.
    return int(bench_cfg.get("--seed") or 0) + 1


def timed_bench_args(config: VAPConfig) -> list[str]:
    args = dict(config.vllm_bench_cfg)
    args.pop("--profile", None)
    args.setdefault("--save-result", None)
    args.setdefault("--save-detailed", None)
    args.setdefault("--result-dir", "/app/VAP/log")
    args.setdefault("--result-filename", "vllm_bench.json")
    return config.build_cli_args(args)


def warmup_bench_args(config: VAPConfig) -> list[str] | None:
    """One wave of the same load before the clock starts. The first requests of a new
    server also pay for compiling its kernels. Whoever sets --num-warmups decides alone.
    """
    bench = config.vllm_bench_cfg
    if "--num-warmups" in bench:
        return None
    args = {
        key: value
        for key, value in bench.items()
        if key not in RESULT_FLAGS
        and key not in ("--profile", "--request-rate", "--burstiness")
        and not key.startswith("--ramp-up")
    }
    prompts = int(bench.get("--num-prompts") or 1000)
    args["--num-prompts"] = min(prompts, int(bench.get("--max-concurrency") or prompts))
    if "--random-output-len" in args:
        args["--random-output-len"] = min(int(args["--random-output-len"]), 32)
    # Other prompts than the timed and the profiled run, so none of them is cached.
    args["--seed"] = int(bench.get("--seed") or 0) + 2
    return config.build_cli_args(args)


def profile_bench_args(config: VAPConfig) -> list[str]:
    args = {k: v for k, v in config.vllm_bench_cfg.items() if k not in RESULT_FLAGS}
    args.pop("--profile", None)
    profile = config.profiler_cfg
    if profile.capture_mode != "manual":
        # bench starts profiling after its test request and optional warmups.
        args["--profile"] = None
    if profile.capture_mode == "mixed":
        # Stagger arrivals only in the tracing pass. The scheduler decides
        # whether prefill and generation requests actually share a step.
        args["--request-rate"] = profile.mixed_request_rate
    if config.profiler_cfg.profile_num_prompts is not None:
        args["--num-prompts"] = config.profiler_cfg.profile_num_prompts
    args["--seed"] = profile_bench_seed(config.vllm_bench_cfg)
    return config.build_cli_args(args)


class BenchmarkLifecycle:
    """Own `vllm bench serve` independently of Torch Profiler.

    Stopping the torch profiler pauses the engine while it exports the trace,
    so `run()` times the workload with the profiler off and `run_profiled()`
    repeats it for the profiler, whose metrics are not representative.
    """

    def __init__(self, config: VAPConfig, master_runner: DockerRunner):
        self.config = config
        self.master_runner = master_runner

    def run(self) -> None:
        if warmup := warmup_bench_args(self.config):
            self._run(warmup, WARMUP_LOG_PATH)
            logger.info(WARM)
        self._run(timed_bench_args(self.config), BENCH_LOG_PATH)
        logger.info("Timed benchmark finished (profiler off)")

    def run_profiled(self) -> None:
        self._run(profile_bench_args(self.config), PROFILE_BENCH_LOG_PATH)
        logger.info("Profiled benchmark finished")

    def _run(self, args: list[str], log_path: str) -> None:
        bench_command = shlex.join(["vllm", "bench", "serve", *args])
        shell_command = f"set -o pipefail; {bench_command} 2>&1 | tee {log_path}"
        logger.debug("Benchmark command: %s", shell_command)
        result = self.master_runner.process.run_shell(
            shell_command,
            demux=True,
        )
        if result.exit_code != 0:
            logger.error(
                "Benchmark failed (exit %s): %s",
                result.exit_code,
                result.combined_text,
            )
            raise RuntimeError(f"vllm bench failed with exit code {result.exit_code}")
