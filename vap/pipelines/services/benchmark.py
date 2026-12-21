from __future__ import annotations

import logging
import shlex

from vap.config import VAPConfig
from vap.runners import DockerRunner

logger = logging.getLogger("VAP")

BENCH_LOG_PATH = "/app/VAP/log/vllm_bench.log"
PROFILE_BENCH_LOG_PATH = "/app/VAP/log/vllm_bench_profile.log"
RESULT_FLAGS = frozenset(
    {"--save-result", "--save-detailed", "--result-dir", "--result-filename"}
)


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
    args = {k: v for k, v in config.vllm_bench_cfg.items() if k not in RESULT_FLAGS}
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
