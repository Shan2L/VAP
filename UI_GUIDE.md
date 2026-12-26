# VAP Web UI Tour

<div class="vap-lead" markdown>

This guide maps every workspace in the VAP browser control plane—from connecting to a bare ROCm server over SSH and inspecting its 3D GPU/PCIe topology, to sweeping parallel layouts in a **Collection**, dragging SLO targets on the **2D Choice Map**, and drilling into **multi-rank PyTorch traces** alongside the **VAP Agent**.

</div>

## Control Plane Map

<p align="center">
  <img src="assets/ui-overview.svg" alt="Annotated VAP Control Plane Workspace Architecture" width="100%" />
</p>

<div class="grid cards" markdown>

-   **1 · Global Navigation & Live Language Toggle**

    Switch across **Setup**, **Trace Analysis**, **Recommendations**, and the **VAP Agent** drawer. Click **English / 中文** at the top right to switch every label and message live without reloading.

-   **2 · Setup & 3D Server Topology (`/` · `launch.html`)**

    Connect to a target Linux GPU host via SSH, inspect its dual-socket CPU/NUMA/GPU/NVMe topology in 3D, run the standalone hardware baseline test, edit model/vLLM/profiler parameters, or launch a validated two-pass run.

-   **3 · Batch Collections & Parallel Planner (`batch.html`)**

    Enumerate valid `TP × PP × DP (+ EP)` layouts by GPU count, whole machine, or custom dimensions. Invalid head/KV-head/expert splits are excluded automatically, OOM layouts are dimmed, and all CLI flags are dry-run verified inside the container image before execution.

-   **4 · 2D SLO Choice Map & Hardware-Limit Waterfall (`recommend.html`)**

    Drag the `(TTFT, TPOT)` crosshair or click scenario presets (`Live chat`, `Coding`, `Batch`) to rank configurations by Goodput at P50/P90/P99. Expand any row for its 4-segment **Hardware-Limit Waterfall** (`Floor · Layout · Software · Unknown`).

-   **5 · Multi-Rank Trace & Kernel Attribution (`workspace.html`)**

    Inspect single runs or A/B pairs across exclusive GPU step categories, runtime power/thermal/KV series, per-layer/per-rank stacks, automated collective wait & Triton AOT cache findings, source SQLite events, and critical-path simulation.

-   **6 & 7 · Contextual Agent Drawer & Docked Live Console**

    Open the **VAP Agent** beside any page—its capsule composer tracks your live page and selected run while gating mutations behind explicit approval. Resize the bottom **Console** bar anytime for live `Run`, `Deploy`, and `Benchmark` logs plus one-click `TensorBoard ↗`.

</div>

---

## End-to-End Decision Loop

| Stage | Workspace | Input | Output / Decision |
| :--- | :--- | :--- | :--- |
| **1. Hardware Baseline** | `Setup` (`/`) | Target SSH host & selected GPUs | Verified BF16/FP8 compute, VRAM/DRAM/disk speeds, and healthy PCIe/xGMI links |
| **2. Parallel Sweep** | `Collections` (`batch.html`) | Valid `TP × PP × DP (+ EP)` layouts & loads | Rehearsed, autonomous two-pass runs (`profiler_off` timing + `seed + 1` rank traces) |
| **3. SLO Selection** | `Recommendations` (`recommend.html`) | `TTFT` / `TPOT` limits & `P50 / P90 / P99` target | Highest-goodput configuration on the 2D Choice Map & Pareto frontier |
| **4. Limit Attribution** | `Recommendations` (expanded row) | Target trace + pure-TP shape reference + hardware test | 4-part waterfall separating **Hardware Floor**, **Layout Cost**, and **Software Gap** |
| **5. Kernel & RCCL Drill-Down** | `Trace Analysis` (`workspace.html`) | Single run or A/B pair | Per-layer stacks, collective wait/predecessor screening, Triton AOT cache diffs, and DAG simulation |

---

## Workspace Breakdown

### 1. Setup (`/` · `launch.html`)

- **Machine & Devices Tab**: Enter any hostname, SSH alias, or `user@host` (or pick from discovered `~/.ssh/config` entries). Once connected, toggle between the interactive **3D Server View** (showing NUMA sockets, PCIe/xGMI lanes, VRAM capacity, and measured GB/s / BF16 TFLOPS) and the **Hardware Test Report** (3,000-round repeatability & 80% VRAM integrity check, FP32/BF16/FP16/FP8/INT8 peaks, and peer copy matrix).
- **Experiment Parameters Tab**: Select discovered model weights, container image, parallelism (`TP`, `PP`, `DP`), benchmark request shape, and **Torch Profiler Capture Mode** (`Manual`, `Prefill`, `Decode`, `Mixed`, `Full`).
- **Action Hierarchy**: Primary **Validate & Run** starts a two-pass run; **Batch Experiments** opens a new Collection pre-seeded with your current setup; quiet utility actions (**Undo**, **All Options**, **Import**, **Export JSON**) stay unobtrusive until needed.

### 2. Collections & Parallel Planner (`batch.html`)

- **Dual-View Switcher (`[Experiment List | Recommendations]`)**: Seamlessly flip between managing a Collection's run queue and analyzing its finished measurements.
- **Parallel Layout Planner**:
  - **By GPU Count / Whole Machine / Custom**: Automatically filters layouts against `num_attention_heads`, `num_key_value_heads` (divisibility or replication), `num_hidden_layers`, and MoE `num_experts`.
  - **Pre-Flight Rehearsal**: Before starting a batch, VAP runs the selected image's own vLLM parser (using zero GPUs) to catch incompatible flags across every row.
  - **Smart Queue Recovery**: Runs execute sequentially in autonomous remote containers; isolated OOM or vLLM validation refusals do not abort unrelated layouts, while 3 consecutive system failures pause the queue safely.

### 3. Parallel Recommendations (`recommend.html`)

- **Service Goal Bar**: Edit `TTFT ≤ s`, `TPOT ≤ ms`, request attainment (`P50`, `P90`, `P99`), and `Max GPUs`, choose one-click presets (`Live chat`, `Coding`, `Batch`), and toggle **Goodput/GPU** vs. **Total Goodput**.
- **Choice Map & Frontier**:
  - **Choice Map**: Displays the highest-goodput measured layout for every `(TTFT, TPOT)` pair; narrow strips within 5% merge into stable neighboring territories. Drag the white target pin to explore tradeoffs live.
  - **Frontier Chart**: Plots Goodput against per-user token speed (`1000 / TPOT`), marking ring attainment shares and hollow single-repeat points.
- **Expandable Hardware-Limit Breakdown**: Click any row in the ranking table to unfold its 4-segment waterfall bar, per-component limits (`Attention`, `GEMM`, `Communication`, `Wait`, `Bubble`, `Idle`, `Context growth`), reconstructed collective pattern, hardware warnings, and direct links to **Open trace analysis** or **Compare trace with baseline**.

### 4. Trace Analysis (`workspace.html`)

- **Single Run vs. A/B Comparison**: Browse the 50 most recent runs, import external `.json` / `.json.gz` / multi-rank `.zip` traces, or compare two runs (`B − A`).
- **Ten Specialized Views**:
  1. **Time breakdown** — Exclusive step duration track + kernel/gap/layer tables;
  2. **Runtime** — Time-series KV cache usage, queueing, GPU clocks, temperatures, throttling, and joules per output token;
  3. **Trace comparison** — Binned per-stream GPU kernel lanes with brush zoom;
  4. **By rank** — Per-GPU compute/communication balance across TP/PP/DP;
  5. **Layers** — Per-decoder-layer breakdown and A/B deltas;
  6. **Kernels** — Aggregated kernel durations, call counts, and medians;
  7. **Communication** — Matched collective spread cycling (`N` shortcut) and concurrent multi-stream communication ratios;
  8. **Source events** — On-demand SQLite browser over raw GPU kernels, runtime launches, and CPU operators;
  9. **Critical path** — Exclusive slowdown bill (`B − A`) and interactive DAG what-if slider;
  10. **Cross-rank** — Peer kernel distributions, launch geometry, and **Triton AOT tuning cache** comparison.

### 5. Contextual Agent & Docked Console

| Safety Tier | Example Capabilities | Execution Policy |
| :--- | :--- | :--- |
| **Read-Only** | `get_machine`, `recommend_layout`, `explain_layout`, `run_perfetto_sql`, `investigate_kernel` | Executes immediately; never starts or mutates GPU workloads |
| **Safe Draft / Check** | `change_config`, `validate_config`, `check_ports`, `check_resources` | Updates UI draft (with Undo) or runs bounded pre-flight checks |
| **Approval-Required** | `start_run`, `stop_run`, `test_machine`, `run_experiments`, `control_collection` | Renders an approval card in the Agent drawer and waits for explicit user confirmation |

- **Live Context Pill**: The Agent composer displays a glowing indicator (`Viewing · Recommendations · <run>`) showing the exact page state passed to typed backend tools.
- **Docked Console**: Press `` Ctrl+` `` or click **Console** on the bottom bar of any page to inspect live logs, stop an active run (with two-click confirmation), or open **TensorBoard ↗** as soon as profiling artifacts are ready.