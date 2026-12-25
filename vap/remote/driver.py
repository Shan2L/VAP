"""Copied into the vLLM container and run there with only the standard library.

The whole workload is driven from inside the container, so it finishes even if
the controller sleeps or loses its connection.
"""

import gzip
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

OUT = Path("/app/VAP/log")
PROFILE = OUT / "vllm-profile"
PLAN = Path("/vap/plan.json")
# Older vLLM versions name the KV cache metric after the GPU.
METRICS = {
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:kv_cache_usage_perc": "kv",
    "vllm:gpu_cache_usage_perc": "kv",
    "vllm:num_preemptions_total": "preemptions",
    "vllm:prompt_tokens_total": "prompt_tokens",
    "vllm:generation_tokens_total": "generation_tokens",
    "vllm:prefix_cache_hits_total": "cache_hits",
    "vllm:prefix_cache_queries_total": "cache_queries",
    "vllm:iteration_tokens_total_sum": "step_tokens_sum",
    "vllm:iteration_tokens_total_count": "step_tokens_count",
    "vllm:spec_decode_num_drafts_total": "drafts",
    "vllm:spec_decode_num_draft_tokens_total": "draft_tokens",
    "vllm:spec_decode_num_accepted_tokens_total": "accepted_tokens",
    "vllm:estimated_flops_per_gpu_total": "flops",
    "vllm:estimated_read_bytes_per_gpu_total": "read_bytes",
    "vllm:estimated_write_bytes_per_gpu_total": "write_bytes",
}
METRICS.update(
    {
        f"vllm:{name}_seconds_{part}": f"{key}_{part}"
        for name, key in (
            ("inter_token_latency", "itl"),
            ("time_per_output_token", "itl"),
            ("time_to_first_token", "ttft"),
            ("request_queue_time", "queue"),
            ("request_prefill_time", "prefill"),
            ("request_decode_time", "decode"),
            ("e2e_request_latency", "e2e"),
        )
        for part in ("sum", "count")
    }
)

# These are split by the values of some labels.
LABELLED = {
    "vllm:num_requests_waiting_by_reason": ("waiting", ("reason",)),
    "vllm:request_success_total": ("ended", ("finished_reason",)),
    "vllm:cudagraph_step_tokens_count": ("graph", ("batch", "runtime_mode")),
    "vllm:cudagraph_step_tokens_sum": ("graph_tokens", ("batch",)),
    "vllm:cudagraph_padding_tokens_total": ("graph_padding", ("batch",)),
}


def log(message):
    with open(OUT / "progress.log", "a", encoding="utf-8") as f:
        f.write(message.replace("\n", " ") + "\n")


def finish(error=""):
    temp = OUT / "state.tmp"
    temp.write_text(json.dumps({"ok": not error, "error": error}), encoding="utf-8")
    temp.replace(OUT / "state.json")


def tail(path, size=3000):
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-size:]
    except OSError:
        return ""


def request(port, path, method="GET"):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}/{path}"
    try:
        with opener.open(urllib.request.Request(url, method=method), timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except OSError:
        return None


def wait_ready(server, plan):
    deadline = time.monotonic() + plan["ready_timeout"]
    while request(plan["port"], "health") != 200:
        if server.poll() is not None:
            raise RuntimeError(
                f"vLLM exited (code {server.returncode}) before becoming ready\n"
                + tail(OUT / "vllm_deploy.log")
            )
        if time.monotonic() > deadline:
            raise RuntimeError("vLLM did not become ready in time")
        time.sleep(2)
    log("vLLM is ready")


def launch(args, name):
    with open(OUT / name, "wb") as sink:
        return subprocess.Popen(
            ["vllm", *args],
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def stop(process):
    for number in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, number)
            process.wait(timeout=60)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def bench(args, name, enough=lambda: False):
    """Return False if the load was cut short because `enough` became true."""
    client = launch(["bench", "serve", *args], name)
    try:
        while client.poll() is None:
            if enough():
                return False
            time.sleep(1)
    finally:
        stop(client)
    if client.returncode:
        raise RuntimeError(
            f"vllm bench failed with exit code {client.returncode}\n" + tail(OUT / name)
        )
    return True


def switch_profiler(plan, action):
    status = request(plan["port"], action, "POST")
    if status is None or not 200 <= status < 300:
        raise RuntimeError(f"{action} returned HTTP {status}")
    log(action.replace("_", " ") + " accepted")


def is_whole(path):
    try:
        if path.suffix == ".gz":
            with gzip.open(path) as f:
                while f.read(1 << 20):
                    pass
            return True
        with open(path, "rb") as f:
            f.seek(max(0, path.stat().st_size - 64))
            return f.read().rstrip().endswith((b"}", b"]"))
    except (OSError, EOFError, zlib.error):
        return False


class Traces:
    """vLLM reports success before every rank has finished writing its trace."""

    def __init__(self, plan):
        self.pattern = re.compile(plan["rank_pattern"])
        self.expected = list(range(plan["ranks"]))
        self.replica = plan.get("replica", 0)
        self.ranks, self.sizes, self.stable = [], None, 0

    def rank(self, name):
        """Data-parallel replicas each count their ranks from 0."""
        rank, own = int(self.pattern.findall(name)[0]), re.search(
            r"(?:^|_)dp(\d+)_", name
        )
        return (
            rank + int(own[1]) * self.replica if own and rank < self.replica else rank
        )

    def complete(self):
        files = {
            p: p.stat().st_size
            for p in PROFILE.iterdir()
            if p.name.endswith((".trace.json", ".trace.json.gz"))
            and len(self.pattern.findall(p.name)) == 1
        }
        self.ranks = sorted(self.rank(p.name) for p in files)
        ready = self.ranks == self.expected and all(files.values())
        self.stable = self.stable + 1 if ready and files == self.sizes else 0
        self.sizes = files
        return self.stable >= 2 and all(map(is_whole, files))

    def wait(self):
        for _ in range(120):
            if self.complete():
                return
            time.sleep(1)
        raise RuntimeError(
            f"Expected {len(self.expected)} rank traces, found ranks {self.ranks}"
        )


class Cards:
    """Link, power and clock of this container's cards while they work."""

    def __init__(self, drm=Path("/sys/class/drm"), dev=Path("/dev/dri"), only=None):
        self.cards = {}
        for node in sorted(dev.glob("renderD*")):
            if only is not None and node.name not in only:
                continue
            device = (drm / node.name / "device").resolve()
            if device.is_dir():
                self.cards[device] = {"node": node.name, "pci": device.name}
        self.samples = {device: [] for device in self.cards}
        self.last = {}
        self.before = {device: self.link_errors(device) for device in self.cards}

    @staticmethod
    def number(path):
        try:
            return float(path.read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def link(self, device):
        """The slowest hop up to the root port; idle links report a lower speed."""
        hops = []
        while (device / "current_link_width").exists():
            speed = self.number(device / "current_link_speed")
            width = self.number(device / "current_link_width")
            if speed and width:
                hops.append((speed * width, speed, int(width)))
            device = device.parent
        return min(hops, default=None)

    @staticmethod
    def link_errors(device):
        """Transfers over the slot that failed and were repeated or lost."""
        found = 0
        for kind in ("correctable", "nonfatal", "fatal"):
            try:
                text = (device / f"aer_dev_{kind}").read_text()
            except OSError:
                continue
            total = re.search(r"TOTAL_ERR_\w+ (\d+)", text)
            found += int(total[1]) if total else 0
        return found

    def gauges(self, device):
        """How busy a card is and what holds its clock back, if the driver tells."""
        try:
            data = (device / "gpu_metrics").read_bytes()
        except OSError:
            data = b""
        if len(data) < 120 or data[2:4] != b"\1\3":
            return {
                "busy": self.number(device / "gpu_busy_percent"),
                "mem_busy": self.number(device / "mem_busy_percent"),
            }
        busy, mem_busy = struct.unpack_from("<HH", data, 0x10)
        (mem_mhz,), (bits,) = (
            struct.unpack_from(kind, data, at)
            for kind, at in (("<H", 0x3A), ("<Q", 0x70))
        )
        found = {"busy": busy, "mem_busy": mem_busy, "mem_mhz": mem_mhz}
        found = {key: value for key, value in found.items() if value != 0xFFFF}
        if bits != 2**64 - 1:
            # Power, current and temperature limits have their own ranges of bits.
            groups = (0, 0xFF), (16, 0xFF), (32, 0xFFFF)
            found["throttle"] = sum(
                1 << i for i, (at, mask) in enumerate(groups) if bits >> at & mask
            )
        return found

    def sample(self):
        for device, rows in self.samples.items():
            sensors = next(iter(device.glob("hwmon/hwmon*")), device)
            power = self.number(sensors / "power1_average")
            clock = self.number(sensors / "freq1_input")
            link = self.link(device)
            rows.append((link, power, clock))
            state = {
                "power_w": power and power / 1e6,
                "mhz": clock and clock / 1e6,
                "link": link and [link[1], link[2]],
                **self.gauges(device),
            }
            used = self.number(device / "mem_info_vram_used")
            state["vram_gib"] = used and used / 2**30
            lent = self.number(device / "mem_info_gtt_used")
            state["gtt_gib"] = lent and lent / 2**30
            for label in sensors.glob("temp*_label"):
                heat = self.number(label.with_name(label.name[:-5] + "input"))
                state[label.read_text().strip() + "_c"] = heat and heat / 1000
            self.last[self.cards[device]["node"]] = {
                key: round(value, 1) if isinstance(value, float) else value
                for key, value in state.items()
                if value is not None
            }
        return False

    def summary(self):
        for device, card in self.cards.items():
            sensors = next(iter(device.glob("hwmon/hwmon*")), device)
            links, power, clock = zip(*self.samples[device] or [(None, None, None)])
            best = max(filter(None, links), default=None)
            cap = self.number(sensors / "power1_cap")
            card.update(
                numa=self.number(device / "numa_node"),
                link_errors=self.link_errors(device) - self.before[device],
                power_cap_w=cap and cap / 1e6,
                link_gt_s=best and best[1],
                link_width=best and best[2],
                limits_c={
                    label.read_text().strip(): limit / 1000
                    for label in sensors.glob("temp*_label")
                    if (limit := self.number(label.with_name(label.name[:-5] + "crit")))
                },
            )
            for key, values, unit in (("power_w", power, 1e6), ("mhz", clock, 1e6)):
                known = [v for v in values if v is not None]
                card[key] = sum(known) / len(known) / unit if known else None
        return list(self.cards.values())

    def save(self):
        text = json.dumps(self.summary())
        (OUT / "hardware.json").write_text(text, encoding="utf-8")


class Host:
    """CPU load and free memory of the whole machine."""

    def __init__(self, proc=Path("/proc"), users=Path("/sys/class/kfd/kfd/proc")):
        self.proc, self.users, self.before = proc, users, {}

    def sample(self):
        now, load = {}, {}
        for line in (self.proc / "stat").read_text().splitlines():
            name, *ticks = line.split()
            if name.startswith("cpu"):
                ticks = [int(tick) for tick in ticks[:8]]
                now[name] = sum(ticks) - ticks[3] - ticks[4], sum(ticks)
                busy, total = (
                    x - y for x, y in zip(now[name], self.before.get(name, now[name]))
                )
                if total > 0:
                    load[name] = round(100 * busy / total, 1)
        self.before = now
        found = {}
        if "cpu" in load:
            found["cpu"] = load.pop("cpu")
            found["cpu_max"] = max(load.values(), default=None)
        if self.users.is_dir():
            found["gpu_users"] = len(list(self.users.iterdir()))
        free = re.search(r"MemAvailable:\s+(\d+)", (self.proc / "meminfo").read_text())
        return found | ({"free_gib": round(int(free[1]) / 2**20, 1)} if free else {})


def read_metrics(text):
    """The few vLLM metrics kept; data-parallel engines are added up."""
    found = {}
    for line in text.splitlines():
        metric = re.split(r"[{ ]", line, maxsplit=1)[0]
        name = METRICS.get(metric)
        if metric in LABELLED:
            first, labels = LABELLED[metric]
            values = [re.search(rf'[{{,]{label}="([^"]*)"', line) for label in labels]
            if all(values):
                name = "_".join([first, *(v[1].lower() for v in values)])
        if name:
            value = float(line.rsplit(" ", 1)[1])
            add = max if name == "kv" else lambda x, y: x + y
            found[name] = add(found[name], value) if name in found else value
    return found


class Timeline:
    """One line per second about vLLM's queue and the cards."""

    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}/metrics"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.cards, self.host, self.load = Cards(), Host(), "timed"

    def sample(self):
        self.cards.sample()
        row = {"t": round(time.time(), 2), "load": self.load}
        try:
            with self.opener.open(self.url, timeout=2) as reply:
                row.update(read_metrics(reply.read().decode("utf-8", "replace")))
        except (OSError, ValueError):
            pass
        try:
            row["host"] = self.host.sample()
        except (OSError, ValueError):
            pass
        with open(OUT / "runtime.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**row, "cards": self.cards.last}) + "\n")
        return False


def collect_tuning(plan, since):
    try:
        done = subprocess.run(
            ["python3", "-I", "-c", plan["autotune"], "--collect-since", str(since)],
            capture_output=True,
            timeout=60,
        )
        if done.returncode == 0:
            (OUT / "tuning_rows.json").write_bytes(done.stdout)
    except (OSError, subprocess.TimeoutExpired):
        log("Skipped the optional Triton inventory")


def run(plan, server):
    wait_ready(server, plan)
    if plan.get("warmup"):
        bench(plan["warmup"], "vllm_bench_warmup.log")
        log("Warm-up finished")
    timeline = Timeline(plan["port"])
    bench(plan["bench"], "vllm_bench.log", timeline.sample)
    timeline.cards.save()
    log("Timed benchmark finished (profiler off)")
    if not plan["profiled"]:
        return
    if plan["manual"]:
        switch_profiler(plan, "start_profile")
    traces, timeline.load = Traces(plan), "profiled"

    def enough():
        return timeline.sample() or traces.complete()

    # With a step limit the traces are written long before the load ends.
    if bench(plan["profiled"], "vllm_bench_profile.log", enough):
        if plan["manual"]:
            switch_profiler(plan, "stop_profile")
        log("Profiled benchmark finished")
        traces.wait()
    log(f"All {plan['ranks']} rank traces are complete, stopping vLLM")


def main():
    PROFILE.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    try:
        shutil.copyfile(
            Path(plan["serve"][0], "config.json"), OUT / "model_config.json"
        )
    except OSError:
        log("The model has no readable config.json")
    since = time.time_ns()
    log("Starting vLLM")
    server = launch(["serve", *plan["serve"]], "vllm_deploy.log")
    error = ""
    try:
        run(plan, server)
        if plan["profiled"]:
            collect_tuning(plan, since)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    finally:
        stop(server)
    finish(error)
    return 1 if error else 0


if __name__ == "__main__":
    raise SystemExit(main())
