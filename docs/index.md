# VAP

<div class="vap-hero" markdown>

![VAP — vLLM profiling control plane](assets/vap-banner.svg){ .vap-banner }

<p class="vap-kicker">Hardware-grounded vLLM parallel selection &amp; profiling control plane</p>

## From hardware truth to parallel layout decisions and trace evidence

Connect to a ROCm GPU server over SSH, verify GPU and link health, sweep valid
TP/PP/DP/EP layouts in a Collection, pick the highest-goodput configuration for
your TTFT/TPOT SLOs, and drill into per-layer and per-kernel trace evidence.

[Open the User Guide](user-guide.md){ .md-button .md-button--primary }
[Web UI Reference](ui.md){ .md-button }
[Agent and Skills](agent.md){ .md-button }
[Deployment and Architecture](deployment.md){ .md-button }

</div>

<div class="grid cards" markdown>

-   **What is VAP?**

    A control plane for measuring ROCm GPU hardware health, running clean
    profiler-off benchmarks and Torch Profiler captures, recommending optimal
    single-node parallel layouts, and attributing trace bottlenecks.

-   **Why use it?**

    It replaces ad-hoc SSH/Docker scripts and paper-spec guesses with autonomous
    remote execution, image-verified CLI options, measured SLO choice maps, and
    hardware-limit gap breakdowns.

-   **How do I use it?**

    Start VAP on Linux or Windows, connect to a target GPU host, run a hardware
    test or single/batch Collection, and inspect recommendations and traces in
    one authenticated workspace.

</div>

---

## What VAP Does

VAP is designed for engineers who need evidence from real vLLM workloads rather
than a one-off service launch. It coordinates the full profiling lifecycle while
keeping configuration, logs, and trace artifacts together.

```mermaid
flowchart LR
    Control["Controller (Linux or Windows)"] -->|"SSH and Docker"| Probe["Hardware Baseline Probe"]
    Control -->|"Zero-GPU Rehearsal"| Plan["Collection Layout Planner"]
    Plan --> Driver["Two-Pass Container Driver"]
    Probe --> Recommend["2D SLO Choice Map and Limit Gap"]
    Driver --> Recommend
    Driver --> Studio["Multi-Rank Trace Studio"]
```

## Why VAP Exists

<div class="grid cards" markdown>

-   **Hardware-grounded baselines**

    Standalone GPU, memory, interconnect, and disk probes catch degraded PCIe
    lanes, thermal throttling, or faulty cards before they skew your benchmarks.

-   **Unpolluted two-pass timing**

    Throughput and TTFT/TPOT quantiles are always measured with the profiler off;
    Torch Profiler runs in a separate `seed + 1` pass and stops once all rank
    traces flush.

-   **SLO-driven layout decisions**

    Drag `(TTFT, TPOT)` limits on a zero-interpolation 2D Choice Map to pick the
    highest-goodput configuration at P50/P90/P99, then inspect its distance from
    hardware limits.

-   **Approval-gated AI copilot**

    The contextual VAP Agent inspects machine health, ranks Collections, explains
    hardware-limit gaps, and queries Perfetto SQL—while requiring explicit human
    approval before starting or stopping any GPU workload.

</div>

## How a Two-Pass Run Works

```mermaid
sequenceDiagram
    participant User
    participant VAP as VAP Controller
    participant Host as Target GPU Container
    participant VLLM as vLLM Engine
    participant Analysis as Choice Map and Trace Studio

    User->>VAP: Validate setup or start Collection
    VAP->>Host: Pre-flight GPU, port, image check and start container
    Host->>VLLM: Launch vLLM and wait for health endpoint
    Host->>VLLM: Warmup and Pass 1 timed benchmark (profiler OFF)
    Host->>VLLM: Start profiler, run Pass 2 capture (seed + 1), stop profiler
    Host->>Host: Wait for all rank traces and scan Triton AOT cache
    Host-->>VAP: Fetch bench JSON, runtime telemetry, traces and remove container
    VAP-->>Analysis: Goodput Choice Map, Hardware-Limit Gap, Perfetto and TensorBoard
```

## Quick Start

Install or update:

```bash
curl -fsSL https://raw.githubusercontent.com/Shan2L/VAP/main/bootstrap.sh | bash
```

Start VAP:

```bash
~/.local/bin/vap start
```

The service binds to `0.0.0.0:8899` by default and prints tokenized local,
hostname, and LAN IP candidates. Open a candidate that is reachable from your
trusted network.

!!! warning "Security boundary"

    VAP uses host networking, ROCm devices, and elevated Docker capabilities for
    profiling. The Web UI requires a session token but does not provide TLS.
    Run only trusted images, models, and configurations. Use
    `--host 127.0.0.1` with an SSH tunnel on untrusted networks.

## Choose the Right Document

- Start with the [User Guide](user-guide.md) for installation, configuration,
  Web UI, CLI, Agent usage, outputs, and troubleshooting.
- Use the [Web UI Reference](ui.md) for every panel, toolbar action, button
  state, log area, and Agent control.
- Read [Agent and Skills](agent.md) for the reasoning layer, tool safety model,
  approval flow, and TorchProfilerTraceSkill.
- Use the [Deployment and Technical Report](deployment.md) for architecture,
  security boundaries, systemd operation, lifecycle behavior, and production
  readiness.
- Review [Third-Party Notices](THIRD_PARTY_NOTICES.md) for attribution and
  license information.
