<p align="center">
  <img src="assets/vap-banner.svg" alt="VAP — Hardware-Grounded vLLM Parallel Selection & Profiling Control Plane" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/Target-AMD%20ROCm%20%2B%20vLLM-0F766E?style=flat-square" alt="AMD ROCm + vLLM" />
  <img src="https://img.shields.io/badge/Controller-Linux%20%7C%20Windows%20SSH-1E293B?style=flat-square" alt="Linux | Windows SSH Controller" />
  <img src="https://img.shields.io/badge/UI-English%20%7C%20%E4%B8%AD%E6%96%87-0D9488?style=flat-square" alt="Bilingual UI" />
</p>

<p align="center">
  <b><a href="USER_GUIDE.md">User Guide</a></b> ·
  <b><a href="UI_GUIDE.md">Web UI Tour</a></b> ·
  <b><a href="AGENT_GUIDE.md">Agent &amp; Skills</a></b> ·
  <b><a href="DEPLOYMENT_AND_TECHNICAL_REPORT.md">Architecture &amp; Operations</a></b> ·
  <b><a href="windows/README.md">Windows Controller</a></b>
</p>

---

**VAP** is a hardware-grounded control plane for **vLLM parallel layout selection, clean benchmarking, and multi-rank PyTorch trace attribution** on AMD ROCm GPUs.

From a single Linux or Windows workstation, VAP connects to bare Linux GPU servers over SSH and Docker **with zero target-side agent installation**—verifying real silicon health, sweeping valid `TP × PP × DP (+ EP)` layouts, mapping the highest-goodput configuration across interactive `TTFT / TPOT` SLOs, and decomposing every per-token millisecond against measured hardware limits and rank-level traces.

## Why VAP?

| Capability | What VAP Replaces | How VAP Solves It |
| :--- | :--- | :--- |
| **Measured Hardware Truth** | Guessing from datasheet TFLOPS or running on silently degraded PCIe/NUMA links | Standalone `vap probe` / UI hardware test measures per-card BF16/FP16/FP8/INT8 compute, VRAM & DRAM bandwidth, disk read speed, and peer copy rates—flagging degraded PCIe widths, ECC/repeatability faults, and thermal throttling before benchmarking. |
| **Unpolluted Two-Pass Timing** | Measuring throughput while Torch Profiler is active or reusing prefix caches | Autonomous in-container driver (`vap/remote/driver.py`) runs warmup, records **profiler-off** `vllm bench serve` metrics first, then captures a clean `seed + 1` Torch Profiler pass and stops as soon as all rank traces flush. |
| **2D SLO Choice Map & Goodput** | Comparing raw throughput averages while ignoring tail TTFT/TPOT violations | Interactive 2D Choice Map (`choice-map.js`) and 3-axis Pareto frontier evaluate per-request Goodput at **P50 / P90 / P99** across every `(TTFT, TPOT)` limit pair—with zero interpolation. |
| **Hardware-Limit & Trace Attribution** | Staring at multi-GB JSON traces without knowing whether layout or software is at fault | Splits measured TPOT into **Hardware Floor**, **Parallel Layout Cost**, and **Software Gap**, then drills directly into 11-category GPU step breakdowns, unnamed RCCL collective reconstruction, Triton AOT cache diffs, and critical-path simulation. |

## End-to-End Architecture

```mermaid
flowchart LR
    subgraph Control["Controller (Linux or Windows)"]
        UI["Web Workspaces and CLI"]
        Planner["Collections and Layout Planner"]
        Engine["Choice Map, Limit Gap, Trace SQLite"]
        Agent["Approval-Gated VAP Agent"]
    end

    subgraph Target["Target ROCm GPU Host (SSH and Docker Only)"]
        Probe["Hardware Probe Kit"]
        Rehearse["Container CLI Option Rehearsal"]
        Driver["Two-Pass Autonomous Driver"]
    end

    UI --> Planner
    Planner -->|"Zero-GPU validation"| Rehearse
    UI -->|"Standalone baseline"| Probe
    Planner -->|"Resumable SSH session"| Driver
    Probe --> Engine
    Driver -->|"Bench JSON, Traces, Telemetry"| Engine
    Engine <-->|"Typed read and explain tools"| Agent
```

---

## Quick Start

### 1. One-Command Linux Installation

Install or update VAP directly on a Linux x86_64 host (installs pinned, SHA256-verified `uv` and Perfetto `trace_processor` into `~/.vap`):

```bash
curl -fsSL https://raw.githubusercontent.com/Shan2L/VAP/main/bootstrap.sh | bash
vap start
```

### 2. One-Command Remote SSH Tunnel

Deploy and tunnel a remote Linux host to your local browser in one command:

```bash
ssh -t -L 8899:127.0.0.1:8899 {user}@{hostname} \
  'curl -fsSL https://raw.githubusercontent.com/Shan2L/VAP/main/bootstrap.sh | bash && exec ~/.local/bin/vap start --host 127.0.0.1'
```

Open the tokenized URL printed in the terminal (VAP exchanges the startup token for an `HttpOnly; SameSite=Strict` session cookie and strips the token from the address bar). Or set a persistent Web UI password with `vap password`.

### 3. Zero-Install Remote Control (Windows or Linux Workstation)

Run the control plane locally and drive remote Linux GPU servers over SSH (targets only need SSH, Docker, and ROCm—no VAP installation required on the GPU server):

- **Windows**: Double-click `windows\Open-VAP.cmd` or run `windows\Start-VAP.ps1` (opens `http://localhost:18991/`, stores state under `%LOCALAPPDATA%\VAP`). See [windows/README.md](windows/README.md).
- **From Source**:
  ```bash
  uv venv .venv --python 3.12
  uv pip install --python .venv/bin/python -e .
  uv run --no-sync vap start --host 127.0.0.1
  ```

---

## Web Control Plane Tour

Switch between **English / 中文** live from the top-right header without reloading.

| Workspace | Route | Core Workflow |
| :--- | :--- | :--- |
| **Setup & 3D Topology** | `/` (`launch.html`) | Connect to an SSH host (key or memory-only password), inspect the interactive 3D dual-socket/GPU topology (`scene.js`), run standalone hardware health checks, configure capture windows (`Manual`, `Prefill`, `Decode`, `Mixed`, `Full`), and launch validated single runs. |
| **Collections & Parallel Planner** | `/public/batch.html` | Group experiments for one model on one host. Enumerate valid `TP / PP / DP / EP` layouts by GPU count, whole machine, or custom dimensions—automatically filtering invalid head/KV-head/expert splits, dimming OOM layouts, and rehearsing every CLI flag inside the target vLLM image before queuing. |
| **Recommendations & Limit Gap** | `/public/recommend.html` | Drag the 2D SLO crosshair or pick presets (`Live chat`, `Coding`, `Batch`) to rank configurations by **Goodput/GPU** or **Total Goodput** at P50/P90/P99. Expand any row for a 4-part **Hardware-Limit Waterfall** and jump straight into single or A/B trace analysis. |
| **Trace Analysis** | `/public/workspace.html` | Analyze single runs or A/B pairs across `Time breakdown`, `Runtime` (live KV cache, power/thermal throttling, joules/token), `Trace comparison`, `By rank`, `Layers`, `Kernels`, `Communication`, `Source events`, `Critical path`, and `Cross-rank` views, or open full traces in **Perfetto ↗** / **TensorBoard ↗**. |
| **Docked Console & Agent** | Every page + `index.html` | Resize the live bottom log drawer (`Run`, `Deploy`, `Benchmark` logs) on any page, or open the contextual **VAP Agent** drawer—which sees your active page/selection and requires explicit human approval before starting or stopping any GPU workload. |

---

## Deep-Dive Analysis Capabilities

### 1. Hardware-Limit Gap & Unnamed RCCL Reconstruction

Clicking any measured configuration on the **Recommendations** page decomposes per-output-token latency (`TPOT`) without using kernel durations from any run or empirical curve-fitting:

- **Work** comes strictly from model architecture (`config.json` + matrix shapes observed in a traced pure-TP reference run) and active request context.
- **Speed** comes strictly from healthy GPUs and links measured on the same machine by the standalone hardware test.
- **Waterfall Buckets**:
  1. **Must-spend (Whole-machine floor)** — reading weights/KV cache and computing matrices once, evenly shared across all GPUs;
  2. **Saveable by layout** — extra weight reads across replicas/stages, GQA KV head replication (`tp > kv_heads`), and mandatory collective transfers;
  3. **Saveable by software** — excess kernel/collective execution time above the layout limit, peer wait, pipeline bubbles, and GPU idle gaps;
  4. **Unknown limit** — operators without a closed-form lower bound (such as MoE routed experts or linear attention), explicitly labeled rather than guessed.
- **Unnamed Collective Naming** (`vap/analysis/parallel/exchange.py`): vLLM invokes custom/RCCL collectives that carry no operation name in PyTorch traces. VAP reads the active `all2all` manager from `vllm_deploy.log` and names DP/EP/TP exchanges only when per-step kernel counts match ≥ 90% of decode steps.

### 2. Automated Multi-Rank Screening & TP Barrier Impact

In **Trace Analysis → Findings**, VAP scans all retained steps of the selected phase without requiring synchronized cross-GPU clocks:

| Signal | Default Screening Rule (`vap/analysis/diagnostics.py`) | Reported Evidence |
| :--- | :--- | :--- |
| **Collective wait** | `max − min` duration ≥ `20 µs` and ≥ `25%` of longest member | Fastest & slowest member ranks, durations, and source event IDs |
| **Compute imbalance** | Peak rank compute exceeds peer median by ≥ `20 µs` and ≥ `10%` | Per-step compute occupancy (excluding copies) and longest kernel sample |
| **Exposed communication** | Matched communication outside compute ≥ `20 µs` and ≥ `10%` of step (≤ `20%` overlapped) | Local interval union per TP group |
| **Preceding kernel** | Same-name immediate compute predecessor before a wait signal exceeds peer median by ≥ `5 µs` and ≥ `25%` | Direct jump to each rank's predecessor kernel, `Investigate kernel ↗`, and modeled **TP barrier impact** |

- **Repeated Signals**: Require at least 3 hits and ≥ 50% of retained steps in the phase.
- **TP Barrier Impact** (`vap/analysis/impact.py`): Ranks up to 32 `(kernel, TP group)` pairs per phase by conservatively bounding local step savings (`max(x) - max(x - cut)`) across consecutive matched TP All-reduces, normalized over all retained steps.

### 3. Triton Autotuning Cache Consistency

After a profiled run finishes, VAP performs a fast CPU-only scan (≤ 20 s, no GPU execution, no pickle execution) of fresh worker caches under `$VLLM_CACHE_ROOT/torch_compile_cache/torch_aot_compile/<build>` before removing the container:

- Pairs embedded Triton kernel metadata, AMD `.hsaco` code object digests, and Inductor `.best_config` settings into `autotune.json` (bound to the exact trace signature).
- Surfaces cross-rank compile/autotune divergences in **Trace Analysis → Findings → Tuning cache** and **Investigate kernel ↗** so uneven block sizes or num-warps across ranks are caught immediately.
- Offline CLI inspection for retained builds:
  ```bash
  python -m vap.analysis.autotune --build "$VLLM_AOT_BUILD" --kernel triton_poi_fused_add_2.kd
  ```

### 4. Critical-Path Slowdown Bill & What-If Simulation

In **Trace Analysis → Critical path**:

- **Slowdown breakdown** (A/B mode): Exclusive category deltas (`B − A`) per token or step, keeping raw overlapping kernel/collective drill-downs separate from exclusive bars.
- **Dependencies and simulation**: Compresses per-stream events and matched TP collectives (`All-reduce`, `All-gather`, `Reduce-scatter`) into a DAG for the representative step. Drag the trial slider to shorten a single call, one rank's calls, or all calls of a kernel—live-recomputing trial arrivals, slack, and shifting bottleneck ranks in the browser.

---

## CLI Reference

```text
vap start [--host HOST] [--port PORT] [--tls-cert PEM] [--tls-key PEM]
vap password                        # Set or update Web UI login password
vap run [--config FILE]             # Run headless deployment, benchmark & profiling
vap probe ...                       # Run standalone hardware or image communication probe
vap attribute ...                   # Offline per-layer compute vs. RCCL trace attribution
vap scaling analyze ...             # Offline repeated TP sweep & joint SLO report
vap clean [--logs-dir DIR]          # Safely clean managed run logs
vap uninstall [--purge] [--yes]     # Remove managed Linux installation
```

### Offline TP Sweep CLI (`vap scaling`)

Analyze repeated profiler-off TP sweeps from a JSON or legacy TSV manifest without GPUs:

```bash
vap scaling analyze --manifest sweep.json --out report \
    --ttft-s 2 --tpot-ms 50 --attainment 0.95
```

---

## Project Layout & Runtime Storage

```text
vap/
├── cli.py & main.py        # CLI entry points & local/remote workflow dispatch
├── config.py & validation.py # Strict Pydantic schemas & shell/port/device checks
├── remote/                 # Zero-install SSH, container driver, option probe & HIP/C bench kit
├── pipelines/              # Local Docker & distributed Ray + PTP/PHC Clock Probe pipelines
├── analysis/               # Attribution, diagnostics, Choice Map, Goodput & hardware limits
├── server/                 # Authenticated HTTP server, Collections queue & trace SQLite index
└── agent/                  # OpenAI-compatible tool runtime, workbench tools & approval store
public/                     # Vanilla ES/CSS workspaces, 3D server view & live EN/ZH dictionary
frontend/                   # Three.js bundle build (scene.js) & Node 24 UI/i18n test suite
windows/                    # Windows controller launcher (Open-VAP.cmd, Start-VAP.ps1)
```

Managed runtime state lives under `VAP_HOME` (`~/.vap` on Linux, `%LOCALAPPDATA%\VAP` on Windows):
`config.json`, `collections/`, `machines/`, `logs/`, `cache/`, `tmp/configs/`, and `agent.sqlite3`.

---

## Security & Verification

- **Container Privileges**: ROCm profiling uses host networking, host IPC, `/dev/kfd`, `/dev/dri/renderD*`, `SYS_ADMIN`, `SYS_PTRACE`, and `seccomp=unconfined`. Run only trusted images, weights, and configurations.
- **Network & Auth**: Every server session enforces token/password authentication (`SameSite=Strict` cookie + `Origin` verification) and masks secret environment variables (`TOKEN`, `KEY`, `SECRET`, `PASSWORD`) across exports and Agent prompts. Use `--tls-cert`/`--tls-key` or `--host 127.0.0.1` over SSH tunnels on untrusted networks.
- **Test Suites**:
  ```bash
  python -m unittest discover -s tests
  (cd frontend && npm test && npm run build)
  node tests/kernel_gap.cjs && node tests/critical_model.cjs && node tests/trace_views.cjs
  ```

Multi-rank PyTorch trace fusion is adapted from AMD-AGI TraceLens `TraceFuse` (`2eae9b05`) under the MIT License; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).