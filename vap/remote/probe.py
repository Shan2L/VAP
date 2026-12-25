"""What the RCCL and the math library of one vLLM image reach; runs inside it.

Whether the hardware is healthy is decided by bench/bench.py, without any image.
"""

import importlib.util
import json
import os
import socket
import statistics
import sys
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).parent))
import driver  # noqa: E402
import rules  # noqa: E402

MARK = "VAP_PROBE "
MIB = 1024**2
SIZES = [4096 * 4**i for i in range(8)]
PAIR_SIZES = (4096, 16 * MIB)
REPEATS = 3


def gpu_us(call, count):
    """Mean time per call on the GPU timeline, best of a few rounds."""
    call()
    best = None
    for _ in range(REPEATS):
        first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        first.record()
        for _ in range(count):
            call()
        last.record()
        torch.cuda.synchronize()
        spent = 1000 * first.elapsed_time(last) / count
        best = spent if best is None else min(best, spent)
    return best


def copy_matrix(count):
    """GB/s of a plain copy between every two cards, one pair at a time."""
    size = 64 * MIB
    blocks = [torch.ones(size, dtype=torch.uint8, device=i) for i in range(count)]
    rows = []
    for source in range(count):
        row = []
        for target in range(count):
            if source == target:
                row.append(None)
                continue
            spent = []
            for _ in range(REPEATS + 1):
                torch.cuda.synchronize(source)
                torch.cuda.synchronize(target)
                start = time.perf_counter()
                blocks[target].copy_(blocks[source])
                torch.cuda.synchronize(source)
                torch.cuda.synchronize(target)
                spent.append(time.perf_counter() - start)
            row.append(size / min(spent[1:]) / 1e9)
        rows.append(row)
    return rows


def compute(rank):
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    result = {}
    # Large batch: arithmetic and the power limit. 64 rows: one decode step.
    for name, rows, count in (
        ("gemm_tflops", 8192, 60),
        ("decode_gemm_tflops", 64, 400),
    ):
        left, right = rand(rows, 4096), rand(4096, 8192)
        out = rand(rows, 8192)
        spent = gpu_us(lambda: torch.mm(left, right, out=out), count)
        result[name] = 2 * rows * 4096 * 8192 / spent / 1e6
    # The time left at the narrowest widths is the fixed cost of one small GEMM.
    left, widths = rand(64, 2048), []
    for width in (1, 16, 64, 128, 256, 512, 1024, 2048, 3072):
        right, out = rand(2048, width), rand(64, width)
        widths.append([width, gpu_us(lambda: torch.mm(left, right, out=out), 400)])
    result["small_gemm_us"] = widths
    a, b, c = (torch.ones(64 * MIB, device="cuda") for _ in range(3))
    spent = gpu_us(lambda: torch.add(a, b, out=c), 60)
    result["memory_gb_s"] = 3 * 4 * a.numel() / spent / 1e3
    tiny = torch.ones(1, device="cuda")
    result["launch_us"] = gpu_us(lambda: tiny.add_(1), 2000)
    host = torch.ones(256 * MIB, dtype=torch.uint8).pin_memory()
    card = torch.empty_like(host, device="cuda")
    spent = gpu_us(lambda: card.copy_(host, non_blocking=True), 4)
    result["host_to_card_gb_s"] = host.numel() / spent / 1e3
    return result


def pair_time(rank, pair, port):
    """All-reduce between two cards on the path vLLM uses."""
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.utils import StatelessProcessGroup

    store = StatelessProcessGroup.create("127.0.0.1", port, pair.index(rank), 2)
    comm = PyNcclCommunicator(store, device=torch.cuda.current_device())
    spent = []
    for size in PAIR_SIZES:
        full = torch.ones(size // 4, device="cuda")
        spent.append(gpu_us(lambda: comm.all_reduce(full), calls_per_round(size)))
    pair_time.alive.append(comm)
    return spent


# Destroying RCCL communicators can hang, so they live until the process ends.
pair_time.alive = []


def calls_per_round(size):
    return max(4, min(200, 256 * MIB // max(size, MIB)))


def vllm_collectives(rank, cards, port, size):
    """The same RCCL calls vLLM makes, on the compute stream."""
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.utils import StatelessProcessGroup

    if not hasattr(vllm_collectives, "groups"):
        vllm_collectives.groups = {}
    groups = vllm_collectives.groups
    if cards not in groups:
        store = StatelessProcessGroup.create("127.0.0.1", port, rank, cards)
        groups[cards] = PyNcclCommunicator(store, device=torch.cuda.current_device())
    comm = groups[cards]
    full = torch.ones(size // 4, device="cuda")
    part = torch.ones(size // 4 // cards, device="cuda")
    calls = {
        "all_reduce": lambda: comm.all_reduce(full),
        "all_gather": lambda: comm.all_gather(full, part),
        "reduce_scatter": lambda: comm.reduce_scatter(part, full),
        "broadcast": lambda: comm.broadcast(full, 0),
    }
    if cards == 2:
        calls["send_recv"] = lambda: (
            comm.send(full, 1) if rank == 0 else comm.recv(full, 0)
        )
    return calls


def worker(rank, world, port, folder):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    result = {"compute": None, "collectives": {}, "skipped": {}}

    def share(value):
        values = [None] * world
        dist.all_gather_object(values, value)
        return values

    dist.barrier()
    result["compute"] = share(compute(rank))
    torch.cuda.empty_cache()
    result["pairs"] = {str(size): [] for size in PAIR_SIZES}
    pairs = [(i, j) for j in range(world) for i in range(j)]
    for index, pair in enumerate(pairs):
        dist.barrier()
        spent = pair_time(rank, pair, port + 16 + index) if rank in pair else None
        both = [times for times in share(spent) if times]
        for size, times in zip(PAIR_SIZES, zip(*both)):
            result["pairs"][str(size)].append([*pair, statistics.median(times)])
    counts = [2**i for i in range(1, 6) if 2**i <= world]
    if world > 1 and world not in counts:
        counts.append(world)
    for index, cards in enumerate(counts):
        exchange = dist.new_group(list(range(cards)), backend="nccl")
        for size in SIZES:
            calls, error = {}, None
            if rank < cards:
                try:
                    calls = vllm_collectives(rank, cards, port + 1 + index, size)
                except Exception as e:
                    error = f"{type(e).__name__}: {e}"
                source = torch.ones(size // 4, device="cuda")
                target = torch.empty_like(source)
                calls["all_to_all"] = lambda: dist.all_to_all_single(
                    target, source, group=exchange
                )
            # Every member must run the same calls, or the group would hang.
            reports = share((sorted(calls), error))[:cards]
            names = set.intersection(*(set(report[0]) for report in reports))
            for name in sorted(names):
                dist.barrier()
                spent = (
                    gpu_us(calls[name], calls_per_round(size)) if rank < cards else None
                )
                times = share(spent)[:cards]
                rows = result["collectives"].setdefault(name, {})
                rows.setdefault(str(cards), []).append([size, statistics.median(times)])
            for report in reports:
                if report[1]:
                    result["skipped"][str(cards)] = report[1]
    if rank == 0:
        Path(folder, "result.json").write_text(json.dumps(result), encoding="utf-8")
    dist.barrier()
    # Tearing down RCCL communicators can hang; everything is saved already.
    sys.stdout.flush()
    os._exit(0)


def free_port(count):
    for port in range(29600, 40000, count):
        held = []
        try:
            for i in range(count):
                held.append(socket.socket())
                held[-1].bind(("127.0.0.1", port + i))
            return port
        except OSError:
            continue
        finally:
            for item in held:
                item.close()
    raise RuntimeError("no free ports")


def main():
    world = torch.cuda.device_count()
    if not world:
        raise SystemExit("no GPU is visible")
    folder = Path("/tmp/vap-probe")
    folder.mkdir(exist_ok=True)
    cards, stop = driver.Cards(), threading.Event()

    def watch():
        while not stop.wait(0.5):
            cards.sample()

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    copies = copy_matrix(world)
    torch.cuda.empty_cache()
    mp.spawn(
        worker,
        args=(world, free_port(16 + world * (world - 1) // 2), str(folder)),
        nprocs=world,
    )
    stop.set()
    thread.join()
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    result["copy_gb_s"] = copies
    result["order"] = [
        "%04x:%02x:%02x.0" % (p.pci_domain_id, p.pci_bus_id, p.pci_device_id)
        for p in map(torch.cuda.get_device_properties, range(world))
    ]
    result["names"] = [torch.cuda.get_device_name(i) for i in range(world)]
    result["cards"] = cards.summary()
    vllm = importlib.util.find_spec("vllm")
    result["rules"] = rules.fingerprints(vllm.submodule_search_locations[0])
    result["torch"], result["hip"] = torch.__version__, torch.version.hip
    print(MARK + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
