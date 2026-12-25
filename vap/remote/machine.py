"""Measured abilities of a machine: run the tests there, keep and find the results.

The hardware test brings its own programs and libraries; only it can call a card or a
link faulty. The image check measures the RCCL and math library of one vLLM image.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
import tarfile
import time
from pathlib import Path
from typing import Any

from vap import runtime_paths
from vap.analysis import comm_model, hardware
from vap.remote import pipeline, ssh

MARK = b"VAP_PROBE "
KIT = Path(__file__).with_name("bench") / "kit.tar.xz"


def folder() -> Path:
    return runtime_paths.VAP_HOME / "machines"


# Unpacks the kit from stdin where programs may run, and leaves nothing behind.
LAUNCH = """
import io, os, shutil, signal, subprocess, sys, tarfile, tempfile
def leave(*_):
    raise SystemExit("stopped")
for number in (signal.SIGTERM, signal.SIGHUP):
    signal.signal(number, leave)
home = os.path.expanduser("~/.cache")
def fits(path):
    try:
        s = os.statvfs(path)
    except OSError:
        return False
    free = s.f_bavail * s.f_frsize > 5e8
    return free and not s.f_flag & os.ST_NOEXEC and os.access(path, os.W_OK)
places = [p for p in ("/tmp", "/var/tmp", home, "/dev/shm") if fits(p)]
if not places:
    raise SystemExit("没有可以临时存放测试工具的目录，需要 500 MB 空间")
folder = tempfile.mkdtemp(prefix="vap-hardware-", dir=places[0])
try:
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
        tar.extractall(folder)
    with tarfile.open(folder + "/bench/kit.tar.xz") as tar:
        tar.extractall(folder + "/bench")
    done = subprocess.run([sys.executable, folder + "/bench/bench.py", sys.argv[1]], timeout=1500)
finally:
    shutil.rmtree(folder, ignore_errors=True)
sys.exit(done.returncode)
"""


def command(image: str, devices: list[str]) -> list[str]:
    args = ["docker", "run", "--rm", "-i", "--init", "--ipc", "host"]
    args += ["--network", "host", "--group-add", "video"]
    args += ["--security-opt", "seccomp=unconfined", "--ulimit", "memlock=-1:-1"]
    for device in ["/dev/kfd", *devices]:
        args += ["--device", device]
    script = (
        "mkdir -p /vap && tar -xf - -C /vap && exec timeout 1500 python3 /vap/probe.py"
    )
    return [*args, "--entrypoint", "bash", image, "-c", script]


def _bundle(*names: str) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        for name in names:
            data = (Path(__file__).parent / name).read_bytes()
            if name.endswith(".py"):
                data = data.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    return stream.getvalue()


def _directory(host: str, path: str) -> bool:
    program = f"import os; print(os.path.isdir({path!r}))"
    return ssh.run(host, ["python3", "-"], data=program.encode()).strip() == b"True"


def _ready(host: str, image: str | None, devices: list[str]) -> None:
    failed = [c for c in pipeline.check(host, image, devices) if not c["ok"]]
    if failed:
        raise RuntimeError("；".join(f"{c['name']}：{c['message']}" for c in failed))


def _keep(reply: bytes, **facts: Any) -> dict[str, Any]:
    lines = [line for line in reply.splitlines() if line.startswith(MARK)]
    if not lines:
        raise RuntimeError("测试程序没有返回结果")
    profile = json.loads(lines[-1][len(MARK) :]) | facts
    profile["measured"] = time.strftime("%Y-%m-%d %H:%M:%S")
    label = [facts["kind"], facts.get("image"), facts["devices"]]
    if facts["kind"] == "image":
        # Links change between boots, and a run is explained with the test next to it.
        label.append(profile["measured"])
    label = json.dumps(label)
    key = hashlib.sha256(label.encode()).hexdigest()[:10]
    folder().mkdir(parents=True, exist_ok=True)
    path = folder() / f"{facts['host']}_{key}.json"
    path.write_text(json.dumps(profile, indent=1), encoding="utf-8")
    return profile


def measure(
    host: str, devices: list[str], weights: str | None = None
) -> dict[str, Any]:
    """Test the hardware itself. The folder with the weights is only read."""
    if not KIT.is_file():
        raise RuntimeError("安装包里缺少硬件测试工具，请重新安装 VAP")
    host, devices = ssh.resolve(host), sorted(devices)
    _ready(host, None, devices)
    if weights and not _directory(host, weights):
        weights = None
    request = {"nodes": [Path(d).name for d in devices], "weights": weights}
    data = _bundle("driver.py", "bench/bench.py", "bench/kit.tar.xz")
    args = ["python3", "-c", LAUNCH, json.dumps(request)]
    reply = ssh.run(host, args, data=data, timeout=1800)
    return _keep(reply, kind="hardware", host=host, devices=devices)


def measure_image(host: str, image: str, devices: list[str]) -> dict[str, Any]:
    """Measure the RCCL and math library of an image, not the hardware."""
    host, devices = ssh.resolve(host), sorted(devices)
    _ready(host, image, devices)
    data = _bundle("driver.py", "probe.py", "rules.py")
    reply = ssh.run(host, command(image, devices), data=data, timeout=1800)
    return _keep(reply, kind="image", host=host, image=image, devices=devices)


def stored(host: str | None, kind: str) -> list[dict[str, Any]]:
    """All measurements of one kind on a machine, oldest first. Files without a kind
    were measured inside an image, so they say nothing certain about the hardware."""
    found = []
    for path in folder().glob("*.json") if host else ():
        try:
            profile = json.loads(path.read_text(encoding="utf-8"))
            same = profile["host"] == host and profile.get("kind", "image") == kind
            if same and profile["devices"]:
                found.append((profile["measured"], path.name, profile))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return [row[2] for row in sorted(found, key=lambda row: row[:2])]


def state(host: str | None, devices: list[str]) -> dict[str, Any] | None:
    """The newest hardware test that covers all these cards."""
    for profile in reversed(stored(host, "hardware") if devices else []):
        if set(devices) <= set(profile["devices"]):
            return profile
    return None


def find(host: str | None, image: str | None, devices: list[str]) -> dict | None:
    """The newest check of this image that covers all these cards."""
    for profile in reversed(stored(host, "image") if devices else []):
        same = profile["image"] == image
        if same and set(devices) <= set(profile["devices"]):
            return profile
    return None


def overview(host: str) -> dict[str, Any]:
    """The newest value of every part and link, from tests of any selection."""
    cards: dict[str, dict[str, Any]] = {}
    copies: dict[str, float] = {}
    no_direct: set[str] = set()
    dram: dict[tuple[int, int], float] = {}
    disk, slow_memory = None, []
    for profile in stored(host, "hardware"):
        nodes, bench = hardware.nodes(profile), profile.get("bench") or {}
        found = hardware.faults(profile)
        table = (bench.get("transfers") or {}).get("gb_s") or {}
        cpus = [place for place in table if place.startswith("C")]
        for i, (node, measured) in enumerate(
            zip(nodes, profile["compute"], strict=True)
        ):
            card = cards.setdefault(
                node, {"peak": {}, "to": {}, "from": {}, "faults": []}
            )
            card |= {"pci": profile["order"][i], "measured": profile["measured"]}
            for key, value in (("vram_gb_s", "memory_gb_s"), ("name", "name")):
                card[key] = measured.get(value, card.get(key))
            for kind, values in (bench.get("peak_tops") or {}).items():
                card["peak"][kind] = values[i]
            for cpu in cpus:
                for way, speed in (
                    ("to", table[cpu].get(f"G{i}")),
                    ("from", table[f"G{i}"].get(cpu)),
                ):
                    if speed:
                        card[way][cpu[1:]] = speed
            # One or two cards have nothing to be compared with.
            if len(nodes) > 2 or not card["faults"]:
                card["faults"] = [row for row in found if row["nodes"] == [node]]
        for a, row in zip(nodes, hardware.copies(profile) or [], strict=False):
            for b, speed in zip(nodes, row, strict=True):
                if speed:
                    copies[f"{a}>{b}"] = speed
                    no_direct.discard(f"{a}>{b}")
        for a, b in (bench.get("transfers") or {}).get("no_direct") or []:
            pair = f"{nodes[int(a[1:])]}>{nodes[int(b[1:])]}"
            no_direct.add(pair)
            copies.pop(pair, None)
        for cpu, memory, speed in bench.get("dram_gb_s") or []:
            dram[cpu, memory] = speed
        if bench.get("dram_gb_s"):
            slow_memory = [f for f in found if f["kind"] in ("dram", "cpu_memory")]
        disk = bench.get("disk") or disk
    return {
        "cards": cards,
        "copies": copies,
        "no_direct": sorted(no_direct),
        "dram": [[*key, speed] for key, speed in sorted(dram.items())],
        "slow_memory": slow_memory,
        "disk": disk,
    }


def report(profile: dict[str, Any]) -> str:
    """The hardware test as text."""
    lines = [f"{profile['host']}  {profile['measured']}", ""]
    found = hardware.faults(profile)
    lines += [f"异常：{row['text']}" for row in found] or ["未发现异常的卡或链路"]
    lines.append("")
    for name, card in zip(profile["order"], profile["compute"], strict=True):
        if card:
            lines.append(f"{name}  {card['name']}  显存 {card['memory_gb_s']:.0f} GB/s")
    bench = profile["bench"]
    for name, values in bench["peak_tops"].items():
        lines.append(f"{name:5} T/s  " + "  ".join(f"{v:6.1f}" for v in values))
    for cpu, node, speed in bench["dram_gb_s"]:
        lines.append(f"CPU {cpu} -> 内存 {node}  {speed:6.1f} GB/s")
    disk = bench.get("disk")
    if disk:
        name = "、".join(disk["drives"]) or disk["source"]
        lines.append(
            f"磁盘 {name}（{disk['fs']}）  8 路 {disk['gb_s']:.2f} GB/s，"
            f"单路 {disk['one_gb_s']:.2f} GB/s"
        )
    copies = bench.get("transfers")
    if copies:
        lines += ["", "TransferBench GB/s（行 = 源，列 = 目标）"]
        lines.append("      " + "".join(f"{place:>7}" for place in copies["places"]))
        lines += [
            f"{a:6}"
            + "".join(
                f"{row[b]:7.1f}" if b in row else "      -" for b in copies["places"]
            )
            for a, row in copies["gb_s"].items()
        ]
        if copies.get("no_direct"):
            lines.append(f"{len(copies['no_direct']) // 2} 对卡不能直接互拷")
    lines += [f"未测 {name}：{why}" for name, why in bench["failed"].items()]
    return "\n".join(lines)


def image_report(profile: dict[str, Any], hardware_test: dict | None) -> str:
    lines = [f"{profile['host']}  {profile['image']}  {profile['measured']}", ""]
    found = hardware.image_findings(profile, hardware_test)
    lines += [row["text"] for row in found] or ["这个镜像没有发现异常"]
    lines.append("")
    lines.append(
        "卡                 大矩阵 TFLOPS  decode 矩阵  启动 us  主机->卡 GB/s"
    )
    for name, card in zip(profile["order"], profile["compute"], strict=True):
        lines.append(
            f"{name:18} {card['gemm_tflops']:12.1f} {card['decode_gemm_tflops']:12.1f}"
            f" {card['launch_us']:8.2f} {card['host_to_card_gb_s']:14.1f}"
        )
    lines += ["", "64 x 2048 x N 小矩阵 us（各卡中位数）"]
    small = [card.get("small_gemm_us") or [] for card in profile["compute"]]
    lines.append(
        "  "
        + "  ".join(
            f"N{rows[0][0]}={statistics.median(us for _, us in rows):.1f}"
            for rows in zip(*small, strict=True)
        )
    )
    lines += ["", "两卡直接拷贝 GB/s（行 = 源，列 = 目标）"]
    lines += [
        "  ".join("    -" if v is None else f"{v:5.1f}" for v in row)
        for row in profile["copy_gb_s"]
    ]
    pairs = hardware.pair_gb_s(profile)
    if pairs:
        count = len(profile["order"])
        lines += ["", "两卡之间走 RCCL 的带宽 GB/s"]
        lines += [
            "  ".join(
                "    -" if i == j else f"{pairs[min(i, j), max(i, j)]:5.1f}"
                for j in range(count)
            )
            for i in range(count)
        ]
    for op in comm_model.PRIMITIVES:
        measured = comm_model.curves(profile, op)
        if not measured:
            continue
        model = comm_model.check(profile, op)
        lines += ["", op]
        if model:
            error = model["median_error"]
            lines[-1] += (
                f"  拟合：每条消息 {model['latency_us']:.1f} us，"
                f"带宽 {model['gb_s']:.1f} GB/s"
                + (
                    f"；推算没测过的卡数，误差中位数 {error:.0%}，最大 {model['worst_error']:.0%}"
                    if error is not None
                    else ""
                )
            )
        for cards, points in sorted(measured.items()):
            lines.append(
                f"  {cards} 卡  "
                + "  ".join(f"{size // 1024}K={us:.0f}us" for size, us in points)
            )
    for cards, error in profile.get("skipped", {}).items():
        lines.append(f"{cards} 卡有未测项目：{error}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="vap probe",
        description="Test the hardware, or with --image the libraries of an image",
    )
    parser.add_argument("host")
    parser.add_argument("--image", help="Check this vLLM image instead")
    parser.add_argument(
        "--devices", required=True, help="Render nodes, e.g. 128,129,130,131"
    )
    parser.add_argument("--weights", help="Model folder, to read its disk")
    args = parser.parse_args(argv)
    devices = [f"/dev/dri/renderD{int(n)}" for n in args.devices.split(",")]
    if args.image:
        found = measure_image(args.host, args.image, devices)
        print(image_report(found, state(found["host"], devices)))
    else:
        print(report(measure(args.host, devices, args.weights)))
    return 0
