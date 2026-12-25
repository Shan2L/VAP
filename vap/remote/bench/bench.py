"""The hardware test: small programs that bring every library they need.

TransferBench copies between CPU and GPU memory, stream.c measures host memory,
peak.hip the arithmetic of every data type; the disk is only read.
"""

import json
import mmap
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import driver  # noqa: E402

DRM = Path("/sys/class/drm")
EMPTY = "vap-hardware-test:empty"
TYPES = ("fp32", "bf16", "fp16", "fp8", "int8", "int4")
MIB = 1024**2
SWEEP = [4096 * 4**i for i in range(9)]


class Kit:
    """Runs the programs with their own loader and libraries, so neither the ROCm nor
    the C library of the machine or of any image takes part."""

    def __init__(self, nodes):
        self.nodes, self.env, self.box = nodes, {}, False
        ids = [self.unique(node) for node in nodes]
        if not all(os.access(p, os.R_OK | os.W_OK) for p in self.devices()):
            self.contain()
        if all(ids):
            self.env["ROCR_VISIBLE_DEVICES"] = ",".join("GPU-" + i for i in ids)
        elif not self.box:
            self.env["ROCR_VISIBLE_DEVICES"] = ",".join(map(str, self.numbers()))

    def devices(self):
        return ["/dev/kfd"] + ["/dev/dri/" + node for node in self.nodes]

    @staticmethod
    def unique(node):
        try:
            text = (DRM / node / "device/unique_id").read_text().strip()
        except OSError:
            return ""
        return text if text.strip("0") else ""

    def numbers(self):
        """Position of the cards in the kernel's list, which the runtime follows."""
        found = []
        nodes = Path("/sys/class/kfd/kfd/topology/nodes").glob("*")
        for folder in sorted(nodes, key=lambda p: int(p.name)):
            text = (folder / "properties").read_text()
            minor = re.search(r"drm_render_minor (\d+)", text)
            name = "renderD" + minor.group(1) if minor else ""
            if name != "renderD0" and os.access("/dev/dri/" + name, os.R_OK | os.W_OK):
                found.append(name)
        return [found.index(node) for node in self.nodes]

    def contain(self):
        """Without rights on the cards only docker can hand them over. The image is
        empty: it contributes no file."""
        try:
            done = subprocess.run(
                ["docker", "import", "-", EMPTY],
                input=bytes(10240),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError:
            done = None
        if not done or done.returncode:
            raise SystemExit("这个用户没有显卡的读写权限，请让管理员把它加入 render 组")
        self.box = True

    def close(self):
        if self.box:
            subprocess.run(
                ["docker", "rmi", EMPTY],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def call(self, name, *args, timeout=300, **env):
        env = {**self.env, **env}
        program = [HERE / "loader", "--library-path", HERE / "lib", HERE / "bin" / name]
        prefix = []
        if self.box:
            prefix = ["docker", "run", "--rm", "--network", "none", "--ipc", "host"]
            prefix += ["--security-opt", "seccomp=unconfined", "--cap-add", "SYS_NICE"]
            prefix += ["--ulimit", "memlock=-1:-1", "-v", f"{HERE}:{HERE}"]
            for device in self.devices():
                prefix += ["--device", device]
            for item in env.items():
                prefix += ["-e", "=".join(item)]
            prefix.append(EMPTY)
        clean = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("LD_", "HSA_", "HIP_", "ROC", "GPU_", "AMD_"))
        }
        done = subprocess.run(
            [*prefix, *map(str, [*program, *args])],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=timeout,
            env={**clean, **env},
        )
        if done.returncode:
            text = done.stderr + done.stdout
            reason = re.search(r"(?:fatal )?error: (.*)", text)
            raise RuntimeError(reason.group(1) if reason else text.strip()[-200:])
        return done.stdout


def direct(nodes, root=Path("/sys/class/kfd/kfd/topology/nodes")):
    """Pairs of cards that reach each other's memory, or None if this driver has no list."""
    names, links, listed = {}, set(), False
    for folder in root.glob("*"):
        minor = re.search(
            r"drm_render_minor (\d+)", (folder / "properties").read_text()
        )
        names[folder.name] = "renderD" + minor.group(1) if minor else ""
        listed = listed or (folder / "p2p_links").is_dir()
        for kind in ("io_links", "p2p_links"):
            for link in (folder / kind).glob("*/properties"):
                target = re.search(r"node_to (\d+)", link.read_text()).group(1)
                links.add((folder.name, target))
    if not listed:
        return None
    index = {name: i for i, name in enumerate(nodes)}
    pairs = {(index.get(names[a]), index.get(names.get(b))) for a, b in links}
    return {pair for pair in pairs if None not in pair}


def tests(cpus, cards, joined=None):
    """Every pair of memories once, then sizes over four kinds of path. Copies between
    cards come apart: one impossible path ends a whole run of TransferBench."""
    places = [f"C{i}" for i in range(cpus)] + [f"G{i}" for i in range(cards)]

    def between(a, b):
        return a[0] == b[0] == "G"

    def apart(a, b):
        i, j = int(a[1:]), int(b[1:])
        return joined is not None and not {(i, j), (j, i)} <= joined

    pairs = [(a, b) for a in places for b in places if a != b]
    lone = [pair for pair in pairs if between(*pair) and apart(*pair)]
    pairs = [pair for pair in pairs if pair not in lone]
    peers = [pair for pair in pairs if pair[0] == "G0" and between(*pair)]
    paths = [("C0", "G0"), ("G0", "C0"), *dict.fromkeys(peers[:1] + peers[-1:])]
    plan = [(a, b, 64 * MIB, False) for a, b in pairs]
    # Small copies by a shader can end in its cache; the DMA engine has none.
    plan += [(a, b, size, True) for a, b in paths for size in SWEEP]
    host = [test for test in plan if not between(*test[:2])]
    return places, host, [test for test in plan if between(*test[:2])], lone


def line(source, target, size, dma, threads):
    # A card does the copy when it can; between two CPUs only the CPU is there.
    runner = next((p for p in (source, target) if p[0] == "G"), source)
    workers = 48 if runner[0] == "G" else threads
    if dma:
        runner, workers = runner.replace("G", "D"), 1
    copies = [f"({source}->{runner}->{target} {workers} {size})"]
    if source[0] == target[0] == "G":
        # An idle target card stays in a slow state; a small copy wakes it.
        copies.append(f"({target}->{target}->{target} 48 {64 * MIB})")
    return f"-{len(copies)} {' '.join(copies)}"


def dram(kit):
    """[CPU node, memory node, GB/s], the best of a few runs."""
    best = {}
    for _ in range(4):
        for line in kit.call("dram").splitlines():
            cpu, node, speed = line.split()
            key = int(cpu), int(node)
            best[key] = max(best.get(key, 0.0), float(speed))
    return [[*key, speed] for key, speed in best.items()]


def speeds(text):
    """GB/s of the first copy of every test."""
    return [float(v) for v in re.findall(r"Transfer 0\s*\D?\s*([\d.]+) GB/s", text)]


def transfers(kit, attempt):
    seen = kit.call("transfer")
    cpus = int(re.search(r"(\d+) configured CPU NUMA", seen).group(1))
    cards = int(re.search(r"(\d+) GPU device", seen).group(1))
    places, host, peers, lone = tests(cpus, cards, direct(kit.nodes))
    threads = max(1, (os.cpu_count() or 1) // (2 * max(1, cpus)))
    pairs, sweep = {place: {} for place in places}, {}

    def measure(plan):
        path = HERE / "transfers.cfg"
        path.write_text("".join(line(*test, threads) + "\n" for test in plan))
        found = speeds(
            kit.call("transfer", path, timeout=900, HIDE_ENV="1", NUM_WARMUPS="5")
        )
        if len(found) != len(plan):
            raise RuntimeError(f"{len(found)} of {len(plan)} copies were measured")
        for (a, b, size, dma), speed in zip(plan, found):
            if dma:
                sweep.setdefault(f"{a}>{b}", []).append([size, speed])
            else:
                pairs[a][b] = speed

    attempt("transfer", lambda: measure(host))
    if peers:
        attempt("peers", lambda: measure(peers))
    if not any(pairs.values()):
        return None
    return {"places": places, "gb_s": pairs, "sweep": sweep, "no_direct": lone}


def mounted(path, table):
    """File system, source and device number of the mount that holds a path."""
    best = None
    for line in table.splitlines():
        left, right = line.split(" - ")
        number, point = left.split()[2], left.split()[4]
        inside = f"{path}/".startswith(point.rstrip("/") + "/")
        if inside and (best is None or len(point) >= len(best[0])):
            best = point, right.split()[0], right.split()[1], number
    return best[1:]


def drives(number, root=Path("/sys/dev/block")):
    """Physical disks behind a device number, through partitions and volumes."""
    try:
        folder = (root / number).resolve(strict=True)
    except OSError:
        return []
    below = sorted((folder / "slaves").glob("*"))
    if below:
        return sorted(
            {
                d
                for item in below
                for d in drives((item / "dev").read_text().strip(), root)
            }
        )
    return [folder.parent.name if (folder / "partition").exists() else folder.name]


def read_speed(path, streams, seconds=4, block=16 * MIB):
    """GB/s of sequential reads that bypass the page cache."""
    file = os.open(path, os.O_RDONLY | os.O_DIRECT)
    count = os.fstat(file).st_size // block
    begin = time.perf_counter()

    def work(stream):
        done, index = 0, stream * count // streams
        with mmap.mmap(-1, block) as buffer:
            while time.perf_counter() < begin + seconds:
                done += os.preadv(file, [buffer], index % count * block)
                index += 1
        return done

    try:
        with ThreadPoolExecutor(streams) as pool:
            total = sum(pool.map(work, range(streams)))
    finally:
        os.close(file)
    return total / (time.perf_counter() - begin) / 1e9


def disk(folder):
    sizes = {p: p.stat().st_size for p in folder.glob("*") if p.is_file()}
    path = max(sizes, key=sizes.get, default=None)
    if not path or sizes[path] < 256 * MIB:
        raise RuntimeError("no weight file of at least 256 MiB")
    kind, source, number = mounted(folder, Path("/proc/self/mountinfo").read_text())
    result = {"fs": kind, "source": source, "drives": drives(number)}
    return result | {"gb_s": read_speed(path, 8), "one_gb_s": read_speed(path, 1)}


def health(kit):
    """Speed of the VRAM and faults of every card."""
    cards = []
    for line in kit.call("health", timeout=900).splitlines():
        pci, speed, runs, wrong, digest, errors, gib, name = line.split("|")
        check = {"runs": int(runs), "wrong": int(wrong), "digest": digest}
        check.update(memory_errors=int(errors), memory_gb=int(gib) * 1.073741824)
        cards.append(
            {"pci": pci, "memory_gb_s": float(speed), "name": name, "check": check}
        )
    return cards


def generation(node):
    """gfx version of a card, as the compiler writes it."""
    minor = node.replace("renderD", "")
    for path in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
        values = dict(re.findall(r"^(\w+) (\d+)$", path.read_text(), re.M))
        version = int(values.get("gfx_target_version", 0))
        if version and values.get("drm_render_minor") == minor:
            parts = version // 10000, version // 100 % 100, version % 100
            return "gfx%d%x%x" % parts
    return "unknown"


def usable(versions, about):
    """Data types every card has; a card the kit was not built for would report
    nonsense instead of failing."""
    known = {"gfx11": about["gfx11"].split(), "gfx12": about["gfx12"].split()}
    strange = sorted(set(versions) - set(known["gfx11"] + known["gfx12"]))
    if strange:
        raise SystemExit("测试工具还不支持 " + "、".join(strange))
    # Only the newer generation has 8 bit floating point matrices.
    new = all(version in known["gfx12"] for version in versions)
    return [name for name in TYPES if name != "fp8" or new]


def run(nodes, weights=None):
    about = json.loads((HERE / "kit.json").read_text())
    supported = usable([generation(node) for node in nodes], about)
    kit, failed = Kit(nodes), {}
    bench = {"peak_tops": {}, "unsupported": [n for n in TYPES if n not in supported]}
    watch, stop = driver.Cards(only=nodes), threading.Event()

    def sample():
        while not stop.wait(0.5):
            watch.sample()

    def attempt(name, action):
        try:
            return action()
        except subprocess.TimeoutExpired:
            failed[name] = "timed out"
        except (RuntimeError, OSError, ValueError, TypeError, AttributeError) as e:
            failed[name] = str(e)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        for name in supported:
            text = attempt(name, lambda name=name: kit.call(name))
            if text:
                bench["peak_tops"][name] = [float(v) for v in text.split()]
        cards = attempt("health", lambda: health(kit)) or []
        bench["dram_gb_s"] = attempt("dram", lambda: dram(kit)) or []
        bench["transfers"] = attempt("transfer", lambda: transfers(kit, attempt))
        bench["disk"] = weights and attempt(
            "disk", lambda: disk(Path(weights).resolve())
        )
    finally:
        stop.set()
        thread.join()
        kit.close()
    order = [(DRM / node / "device").resolve().name for node in nodes]
    if cards and [card["pci"] for card in cards] != order:
        raise SystemExit("显卡的顺序和预期不一致，结果没有保存")
    return {
        "order": order,
        "cards": watch.summary(),
        "compute": cards or [{} for _ in nodes],
        "bench": {**bench, "failed": failed},
        "kit": about["rocm"],
    }


if __name__ == "__main__":
    print("VAP_PROBE " + json.dumps(run(**json.loads(sys.argv[1]))), flush=True)
