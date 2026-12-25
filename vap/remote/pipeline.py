"""Run one experiment on another machine that only offers SSH and Docker."""

from __future__ import annotations

import io
import json
import logging
import math
import posixpath
import re
import shutil
import tarfile
import time
from pathlib import Path

from vap.analysis import autotune, tuning_evidence
from vap.config import VAPConfig, parallel_sizes
from vap.pipelines.services import tuning
from vap.pipelines.services.benchmark import (
    profile_bench_args,
    timed_bench_args,
    warmup_bench_args,
)
from vap.pipelines.services.trace_postprocessor import TracePostprocessor
from vap.postprocess.trace import RANK_PATTERN
from vap.remote import driver, ssh
from vap.validation import GPU_BUSY_VRAM_BYTES

logger = logging.getLogger("VAP")

MODEL_ROOT = "/tmp/vap/models"
OUTPUT = "/app/VAP/log"
# Older VAP services on the target remove stopped containers labelled com.vap.managed.
LABEL = "com.vap.controller.run"
LIVE_LOGS = (
    "progress.log",
    "vllm_deploy.log",
    "vllm_bench.log",
    "vllm_bench_profile.log",
)
POLL_SECONDS = 4

GPU_USERS = r"""
import json, os, pwd, re, subprocess
from pathlib import Path

def gpu_users():
    # The kernel lists memory per process by gpu_id; map that to a render node.
    cards, found = {}, {}
    for node in Path("/sys/class/kfd/kfd/topology/nodes").glob("*"):
        try:
            minor = re.search(r"drm_render_minor (\d+)", (node / "properties").read_text())
            cards["vram_" + (node / "gpu_id").read_text().strip()] = "renderD" + minor[1]
        except (OSError, TypeError):
            pass
    for proc in Path("/sys/class/kfd/kfd/proc").glob("*"):
        try:
            memory = {f.name: int(f.read_text()) for f in proc.glob("vram_*")}
            args = Path("/proc", proc.name, "cmdline").read_bytes().split(b"\0")
            uid = os.stat("/proc/" + proc.name).st_uid
        except (OSError, ValueError):
            continue
        try:
            user = pwd.getpwuid(uid).pw_name
        except KeyError:
            user = str(uid)
        for name, used in memory.items():
            if used >= 2**28 and name in cards:
                found.setdefault(cards[name], []).append(dict(
                    pid=int(proc.name), user=user, gib=used / 2**30,
                    program=args[0].decode("utf-8", "replace")[-60:]))
    return found
"""

CHECK = r"""
import json, socket, subprocess
from pathlib import Path

checks = []
def add(name, ok, message):
    checks.append(dict(name=name, ok=ok, message=message))

add("模型目录", Path(req["model"]).is_dir(), req["model"])
for path in req["mounts"]:
    if not Path(path).exists():
        add("挂载目录", False, path + " 不存在")
nodes = [Path(d).name for d in req["devices"]] or sorted(
    p.name for p in Path("/sys/class/drm").glob("renderD*"))
problems = [] if nodes else ["没有找到 GPU"]
users = gpu_users()
for name in nodes:
    try:
        used = int(Path("/sys/class/drm", name, "device/mem_info_vram_used").read_text())
    except (OSError, ValueError):
        problems.append(name + " 读不到显存，可能不存在")
        continue
    if used > req["busy"]:
        who = "、".join(sorted({"%s 的 %s" % (u["user"], u["program"]) for u in users.get(name, [])}))
        problems.append("%s 已被占用（%.1f GiB%s）" % (
            name, used / 2**30, "，" + who if who else ""))
add("GPU", not problems, "；".join(problems) or "、".join(nodes) + " 空闲")
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("0.0.0.0", req["port"]))
        add("vLLM 端口", True, "%d 可用" % req["port"])
    except OSError:
        add("vLLM 端口", False, "%d 已被占用" % req["port"])
if not req["image"]:
    print(json.dumps(checks))
    raise SystemExit
try:
    done = subprocess.run(["docker", "image", "inspect", "-f", "ok", req["image"]],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    text = done.stderr.decode("utf-8", "replace").strip()
    if not done.returncode:
        add("镜像", True, req["image"])
    elif "No such" in text:
        add("镜像", False, req["image"] + " 不存在，请先在这台机器上拉取")
    else:
        add("Docker", False, text[-200:])
except OSError:
    add("Docker", False, "没有安装")
print(json.dumps(checks))
"""

READ_LOGS = r"""
import json, sys
out = {}
for name, start in json.loads(sys.argv[1]).items():
    try:
        with open("/app/VAP/log/" + name, "rb") as f:
            f.seek(start)
            out[name] = f.read(262144).decode("latin-1")
    except OSError:
        pass
print(json.dumps(out))
"""


class Stopped(Exception):
    pass


class RunFailed(RuntimeError):
    """The experiment did not finish; the message is meant for the user."""


def inspect(config: VAPConfig) -> list[dict]:
    """Check everything a run needs on its machine without changing anything."""
    box = config.container_cfg
    request = {
        "model": config.model_path,
        "mounts": [m.source for m in box.mounts or [] if (m.type or "bind") == "bind"],
        "devices": [d for d in box.devices or [] if "renderD" in d],
        "port": config.vllm_port,
        "image": config.docker_image,
        "busy": GPU_BUSY_VRAM_BYTES,
    }
    program = f"req = {request!r}\n{GPU_USERS}\n{CHECK}".encode()
    return json.loads(ssh.run(ssh.resolve(config.host), ["python3", "-"], data=program))


def check(host: str, image: str | None, devices: list[str]) -> list[dict]:
    """The same checks for a test without a model, and perhaps without an image."""
    request = {"model": "/", "mounts": [], "devices": devices, "port": 0}
    request |= {"image": image, "busy": GPU_BUSY_VRAM_BYTES}
    program = f"req = {request!r}\n{GPU_USERS}\n{CHECK}".encode()
    return json.loads(ssh.run(host, ["python3", "-"], data=program))


class RemotePipeline:
    def __init__(self, config: VAPConfig, log_path: str, run_id: str):
        self.config = config
        self.host = ssh.resolve(config.host)
        self.folder = Path(log_path)
        self.run_id = run_id
        self.record = self.folder / "remote.json"
        self.offsets = {name: 0 for name in LIVE_LOGS}

    # The controller may be restarted at any point; this file is what it resumes from.
    def _save(self, **state) -> None:
        temp = self.record.with_suffix(".tmp")
        temp.write_text(json.dumps({"host": self.host, **state}), encoding="utf-8")
        temp.replace(self.record)

    def run_pipeline(self) -> None:
        state = {}
        if self.record.is_file():
            state = json.loads(self.record.read_text(encoding="utf-8"))
        container = state.get("container")
        try:
            if container is None:
                self._check()
                container = self._create()
                self._save(container=container)
                self._start(container)
            else:
                logger.info("Resuming the run on %s", self.host)
            if not state.get("fetched"):
                self._watch(container)
                self._fetch(container)
                self._save(container=container, fetched=True)
            self._remove(container)
            self.record.unlink()
        except Stopped:
            logger.info("Stop requested; removing the container on %s", self.host)
            if container:
                self._remove(container, patience=60)
            self.record.unlink(missing_ok=True)
            raise SystemExit(143) from None
        self._finish()

    def _check(self) -> None:
        failed = [c for c in inspect(self.config) if not c["ok"]]
        if failed:
            detail = "；".join(f"{c['name']}：{c['message']}" for c in failed)
            raise RunFailed(f"{self.host}：{detail}")
        logger.info("Model, image, port and GPUs are ready on %s", self.host)

    def plan(self) -> dict:
        config, profile = self.config, self.config.profiler_cfg
        model = posixpath.join(MODEL_ROOT, config.model_cfg.model_name)
        return {
            "serve": [model, *config.vllm_deploy_args()],
            "warmup": warmup_bench_args(config),
            "bench": timed_bench_args(config),
            "profiled": profile_bench_args(config) if profile.enable else None,
            "manual": profile.capture_mode == "manual",
            "port": config.vllm_port,
            "ranks": config.parallel_world_size,
            "rank_pattern": RANK_PATTERN.pattern,
            "replica": math.prod(parallel_sizes(config.vllm_deploy_cfg)[:2]),
            "ready_timeout": 1800,
            "autotune": Path(autotune.__file__).read_text(encoding="utf-8"),
        }

    def create_command(self) -> list[str]:
        box = self.config.container_cfg
        args = ["docker", "create", "--init", "--ipc", "host", "--network", "host"]
        args += ["--name", f"vap-{self.run_id}", "--label", f"{LABEL}={self.run_id}"]
        args += ["--cap-add", "SYS_ADMIN", "--cap-add", "SYS_PTRACE"]
        args += ["--group-add", "video", "--security-opt", "seccomp=unconfined"]
        args += ["--ulimit", "memlock=-1:-1", "--ulimit", "nofile=65535:65535"]
        for device in ["/dev/kfd", *(box.devices or ["/dev/dri"])]:
            args += ["--device", device.rstrip("/")]
        for key, value in (box.env_vars or {}).items():
            args += ["--env", f"{key}={value}"]
        mounts = [(m.type or "bind", m.source, m.target) for m in box.mounts or []]
        mounts.append(("bind", self.config.model_cfg.model_path, MODEL_ROOT))
        for kind, source, target in mounts:
            args += ["--mount", f"type={kind},source={source},target={target}"]
        args += ["--entrypoint", "python3", self.config.docker_image]
        return [*args, "/vap/driver.py"]

    def _create(self) -> str:
        reply = ssh.run(self.host, self.create_command())
        return reply.decode().strip().splitlines()[-1]

    def _start(self, container: str) -> None:
        bundle = io.BytesIO()
        source = Path(driver.__file__).read_bytes().replace(b"\r\n", b"\n")
        with tarfile.open(fileobj=bundle, mode="w") as tar:
            for name, data in (
                ("vap/driver.py", source),
                ("vap/plan.json", json.dumps(self.plan()).encode()),
            ):
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(data), 0o644
                tar.addfile(info, io.BytesIO(data))
            folder = tarfile.TarInfo(OUTPUT.strip("/") + "/vllm-profile")
            folder.type, folder.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(folder)
        script = f"docker cp - {container}:/ && docker start {container}"
        self._patiently(script, data=bundle.getvalue())
        logger.info("Started container vap-%s on %s", self.run_id, self.host)

    def _stop_requested(self) -> bool:
        return (self.folder / "stop").exists()

    def _patiently(self, command, *, stoppable=True, patience=None, **options) -> bytes:
        """Repeat an idempotent command until the machine can be reached again."""
        lost = None
        while True:
            if stoppable and self._stop_requested():
                raise Stopped
            try:
                reply = ssh.run(self.host, command, **options)
            except ssh.Unreachable as e:
                if lost is None:
                    lost = time.monotonic()
                    logger.warning(
                        "Lost contact with %s (%s); the run continues there, retrying",
                        self.host,
                        e,
                    )
                if patience is not None and time.monotonic() - lost > patience:
                    raise
                time.sleep(POLL_SECONDS)
                continue
            if lost is not None:
                gap = time.monotonic() - lost
                logger.info("Reconnected to %s after %.0f s", self.host, gap)
            return reply

    def _watch(self, container: str) -> None:
        while True:
            script = (
                f"docker inspect -f '{{{{.State.Status}}}} {{{{.State.ExitCode}}}}' {container}"
                f" && docker exec {container} python3 -c {ssh.shlex.quote(READ_LOGS)}"
                f" {ssh.shlex.quote(json.dumps(self.offsets))} 2>/dev/null || true"
            )
            lines = self._patiently(script).decode().splitlines()
            if not lines:
                raise RuntimeError(f"The run container disappeared from {self.host}")
            if len(lines) > 1:
                try:
                    logs = json.loads(lines[1])
                except ValueError:
                    # The container ended while it was answering. Nothing is lost: the
                    # offsets stay, and all files are fetched at the end.
                    logs = {}
                self._append(logs)
            status = lines[0].split()[0]
            if status not in ("running", "created", "restarting"):
                logger.info("The run on %s has ended", self.host)
                return
            time.sleep(POLL_SECONDS)

    def _append(self, logs: dict[str, str]) -> None:
        for name, text in logs.items():
            data = text.encode("latin-1")
            if name == "progress.log":
                # A partly written last line is read again next time.
                data = data[: data.rfind(b"\n") + 1]
                self._report(data)
            mode = "ab" if self.offsets[name] else "wb"
            with (self.folder / name).open(mode) as f:
                f.write(data)
            self.offsets[name] += len(data)

    def _report(self, progress: bytes) -> None:
        for line in progress.decode("utf-8", "replace").splitlines():
            logger.info("[%s] %s", self.host, line)

    def _fetch(self, container: str) -> None:
        archive = self.folder / "remote.tar"
        self._patiently(
            f"docker cp {container}:{OUTPUT} -", output=archive, timeout=3600
        )
        unpacked = self.folder / "remote-files"
        shutil.rmtree(unpacked, ignore_errors=True)
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        source = unpacked / posixpath.basename(OUTPUT)
        shutil.copytree(source, self.folder, dirs_exist_ok=True)
        size = archive.stat().st_size
        shutil.rmtree(unpacked)
        archive.unlink()
        # The last lines are written after the final poll of a running container.
        progress = self.folder / "progress.log"
        if progress.is_file():
            self._report(progress.read_bytes()[self.offsets["progress.log"] :])
        logger.info("Fetched %.1f MiB of results from %s", size / 2**20, self.host)

    def _remove(self, container: str, patience: float | None = None) -> None:
        self._patiently(
            f"docker rm -f {container} >/dev/null 2>&1; "
            f'test -z "$(docker ps -aq --no-trunc -f id={container})"',
            stoppable=False,
            patience=patience,
        )
        logger.info("Removed the container from %s", self.host)

    def _other_programs(self) -> str:
        """Describe who uses the selected cards; our own container is gone by now."""
        program = f"{GPU_USERS}\nprint(json.dumps(gpu_users()))"
        try:
            users = json.loads(
                ssh.run(self.host, ["python3", "-"], data=program.encode())
            )
        except (ConnectionError, RuntimeError, ValueError):
            return ""
        chosen = [
            posixpath.basename(d)
            for d in self.config.container_cfg.devices or []
            if "renderD" in d
        ]
        programs: dict[tuple[str, str], list[tuple[str, float]]] = {}
        for card in chosen or sorted(users):
            for user in users.get(card, []):
                key = (user["user"], user["program"])
                programs.setdefault(key, []).append((card, user["gib"]))
        return "；".join(
            f"{user} 的 {program}（{'、'.join(sorted({c for c, _ in cards}))}，"
            f"共 {sum(g for _, g in cards):.1f} GiB）"
            for (user, program), cards in programs.items()
        )

    def _explain(self, error: str) -> str:
        """Name the cause of a failed run instead of repeating its traceback."""
        path = self.folder / "vllm_deploy.log"
        log = path.read_text("utf-8", "replace") if path.is_file() else ""
        short = re.search(
            r"Free memory on device \S+ \(([\d.]+)/([\d.]+) GiB\) on startup is less "
            r"than desired GPU memory utilization \(([\d.]+), ([\d.]+) GiB\)",
            log,
        )
        if short:
            free, total, share, wanted = map(float, short.groups())
            text = f"显存不够，vLLM 没有启动：每张卡需要 {wanted} GiB，启动时只剩 {free} GiB。"
            others = self._other_programs()
            if others:
                return f"{text}现在占用这些卡的程序：{others}"
            lower = math.floor((free / total - 0.01) * 100) / 100
            return (
                f"{text}现在没有发现其他程序占用这些卡。可以直接重试，"
                f"或把 --gpu-memory-utilization 从 {share} 降到 {lower}。"
            )
        if "out of memory" in (log + error).lower():
            others = self._other_programs()
            hint = (
                f"现在占用这些卡的程序：{others}"
                if others
                else ("没有发现其他程序占用，请多选几张卡、换小一点的模型或降低并发。")
            )
            return f"显存用完了。{hint}"
        # vLLM repeats the first error in every parent process.
        causes = re.findall(r"\b\w*(?:Error|Exception): [^\n]+", log)
        summary = error.splitlines()[0]
        if causes and "vLLM" in summary:
            summary += f"：{causes[0][:400]}"
        return summary

    def _finish(self) -> None:
        path = self.folder / "state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if not state.get("ok"):
            raise RunFailed(self._explain(state.get("error") or "容器被外部终止"))
        if not self.config.profiler_cfg.enable:
            return
        profile = self.folder / "vllm-profile"
        TracePostprocessor(
            self.config, str(self.folder), None, []
        ).prepare_single_node_trace(str(profile))
        rows = self.folder / "tuning_rows.json"
        if rows.is_file():
            try:
                found = tuning_evidence.validate_workers(
                    json.loads(rows.read_text(encoding="utf-8"))
                )
                tuning.save(str(profile), found)
            except (ValueError, TypeError, KeyError) as e:
                logger.info("Skipping the Triton inventory (%s)", type(e).__name__)
            rows.unlink()
        logger.info("Results are ready in %s", self.folder)
