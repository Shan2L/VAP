<p align="center">
  <img src="assets/vap-banner.svg" alt="VAP - vLLM Profiling Control Plane" width="100%" />
</p>

VAP is a hardware-grounded control plane for vLLM parallel layout selection, repeatable benchmarking, and PyTorch trace attribution on AMD ROCm GPUs. A controller on Linux or Windows can drive target Linux GPU hosts over SSH and Docker without installing agents on the target machine: measure real GPU/memory/link capabilities, run profiler-off timed benchmarks alongside clean profiler passes, map the best TP/PP/DP/EP configuration across latency SLOs, and explain how far each run sits from measured hardware limits.

For day-to-day operation, see the [User Guide](USER_GUIDE.md). For every
frontend panel and button, see the [Web UI Reference](UI_GUIDE.md). For the
reasoning layer, tool safety model, and trace-analysis workflow, see
[Agent and Skills](AGENT_GUIDE.md). For a production-oriented installation
guide, deployment topology, operating procedures, and architecture report, see
[VAP Deployment and Technical Report](DEPLOYMENT_AND_TECHNICAL_REPORT.md).

The project includes:

- `vap/cli.py`: `vap start/password/run/clean/probe/attribute/scaling/uninstall` entry point.
- `vap/server/`: local HTTP control service, Web UI routes, batch Collections, SLO recommendation, and hardware-limit explanation.
- `vap/remote/`: zero-install SSH execution, autonomous in-container driver (`driver.py`), image option rehearsal, and standalone hardware probe (`machine.py`).
- `vap/main.py` & `vap/pipelines/`: local and remote vLLM deployment, profiler-off benchmark, Torch Profiler capture, TensorBoard, and Perfetto.
- `vap/analysis/`: multi-rank trace attribution, collective diagnostics, Goodput/SLO choice map, and measured hardware-limit gap decomposition.
- `vap/agent/`: optional LLM agent, workbench tools, and explicit approval gates.
- `public/`: browser workspaces — `launch.html` (`/` environment setup & hardware check), `workspace.html` (single-run & A/B trace analysis), `recommend.html` & `batch.html` (Collections, parallel planner, SLO choice map & frontier), and `index.html` (console & full Agent view).
- `frontend/`: [3D machine view and i18n/UI test suite](frontend/README.md). Prebuilt browser assets ship with the package.
- `windows/`: [Windows controller scripts](windows/README.md) (`Open-VAP.cmd`, `Start-VAP.ps1`).
- `example-config.json`: single-node default configuration template.

## Setup

Install or update VAP directly from GitHub:

```bash
curl -fsSL https://raw.githubusercontent.com/Shan2L/VAP/main/bootstrap.sh | bash
```

The bootstrap installer keeps a managed source checkout at `~/.local/share/vap/source` and then runs the verified project installer. Set `VAP_REF` to install a specific branch or tag.

### One-command remote deployment

Replace `{user}` and `{hostname}`, then run this command on your local machine:

```bash
ssh -t -L 8899:127.0.0.1:8899 {user}@{hostname} \
  'curl -fsSL https://raw.githubusercontent.com/Shan2L/VAP/main/bootstrap.sh | bash && exec ~/.local/bin/vap start --host 127.0.0.1'
```

The command installs VAP and starts it on the remote host while forwarding remote
`127.0.0.1:8899` to local `127.0.0.1:8899`. Open the tokenized URL printed in
the SSH session in your local browser. Keep the SSH session open; `Ctrl-C`
stops VAP and closes the tunnel.

If you already have a source checkout, run the project installer directly:

```bash
bash install.sh
```

The installer creates `~/.vap`, installs pinned and checksum-verified `uv` and Perfetto binaries into `~/.vap/bin`, creates `~/.vap/venv`, installs VAP and its dependencies in editable mode, verifies the `vap` command, installs a wrapper at `~/.local/bin/vap`, copies the default config to `~/.vap/config.json`, and warms the Perfetto cache under `~/.vap/perfetto-home/`.

The bundled installer currently supports Linux x86_64 only. It fails closed on unknown platforms instead of executing an unverified remote installer. Install `uv` and Perfetto manually when using another platform.

Make sure `~/.local/bin` is in `PATH` if `vap` is not found after installation.

Make sure Docker is available and the configured image, model path, devices, and mounts exist on the host.

## Commands

The installer prints this command summary when it finishes:

- `vap start [--host HOST] [--port PORT] [--tls-cert PEM] [--tls-key PEM]` starts the Web UI and local control server. The default host is `0.0.0.0`.
- `vap password` sets or updates the Web UI sign-in password.
- `vap run [--config FILE] [--visualization-host HOST]` runs deployment, benchmark, profiling, and visualization directly from the CLI.
- `vap probe` measures compute, memory, disk, and interconnect speeds on a target machine.
- `vap attribute` runs offline per-layer compute vs. RCCL trace attribution.
- `vap scaling` analyzes offline tensor-parallel sweeps and joint latency goals.
- `vap clean [--logs-dir DIR]` removes generated logs from VAP's managed logs directory.
- `vap uninstall [--purge] [--remove-source] [--yes]` removes the managed Linux installation. Config and logs are preserved unless `--purge` is used.
- `vap --help` lists commands. Run `vap <command> --help` for command-specific options.

## Uninstall

Stop VAP, then run:

```bash
vap uninstall
```

The default uninstall removes the managed `~/.local/bin/vap` wrapper, VAP executables, its virtual environment, downloaded tools, and caches while preserving `~/.vap/config.json` and `~/.vap/logs/`.

To remove all VAP runtime data and the managed bootstrap source checkout:

```bash
vap uninstall --purge --remove-source
```

Use `--yes` for non-interactive environments. Custom `VAP_HOME` and `VAP_SOURCE_DIR` values should be supplied to the uninstaller in the same way they were supplied during installation.
From a source checkout, `bash uninstall.sh` remains available as a fallback.

## Start the UI

Run the local control server:

```bash
vap start
```

By default, VAP listens on `0.0.0.0:8899`, so trusted machines on the same
network can connect through the server IP or hostname. Use
`vap start --host 127.0.0.1` to restrict access to the local machine.

The server prints local, hostname, and IP candidates with the same per-process
startup token:

```text
VAP session URL candidates:
  Local: http://127.0.0.1:8899/?token=...
  Network candidate: http://vap-host:8899/?token=...
  Network candidate: http://10.0.0.8:8899/?token=...
```

The first request stores the session in a `SameSite=Strict` cookie and removes the token from the visible browser URL. Direct API clients must send the token in `X-VAP-Token`; state-changing requests must also use JSON and a same-origin `Origin` header when one is present.

Hostname/IP entries are candidates, not a reachability guarantee. Remote access
also requires working DNS or routing and a firewall rule allowing `8899/tcp`.

The UI lets you:

- edit VAP configuration values;
- validate ports, model paths, Docker image, devices, mounts, and config structure;
- chat with the Agent panel after an LLM key is configured or validated;
- start or stop a VAP run after validation;
- view current run logs;
- open TensorBoard after it starts successfully;
- open Perfetto UI after the trace processor starts on port `9001`;
- download the current run's `vllm-profile` files as a zip archive.

## Run from CLI

You can also run VAP directly with a config file:

```bash
vap run --config ~/.vap/config.json --visualization-host 127.0.0.1
```

Run outputs are written under `~/.vap/logs/<start time>_<run_name>/`. `run_name`
in the config fills in `{model}` (the last part of the model name) and
`{parallel}` (for example `tp2pp2`); the default `{model}_{parallel}` gives
directories such as `20261007_153000_granite-4.1-8b_tp2pp2`. Set it to any name
of letters, digits, `.`, `_` and `-`, or to an empty string for the start time only.

To remove generated logs:

```bash
vap clean
```

## Scaling and trace workspace

Open **Analysis** in the authenticated VAP UI, then choose **Scaling & Trace**.
The existing viewer and report workflow remain available. The new workspace
uses the same login and reads the latest 50 runs. Pick two runs with rank
traces and click Analyze. Set the decoder layer count when model metadata is
unavailable. Existing attribution caches before schema 14 are recomputed.

- A single run opens on **时间拆解**: GPU time by category, then the kernels,
  idle gaps or layers behind it. Traces without vLLM step markers are averaged
  over the whole capture and have no layer view. Kernel rows add up durations,
  so concurrent kernels count separately. Categories never overlap.
- **时间轴** shows every GPU kernel by stream for one rank. Drag on the
  overview to select a window. The table below sums the kernels inside it.
- Compare phase times, ranks, layers and kernels. A timing verdict requires
  comparable, unprofiled measurements. The TP reference also requires the same
  measured active sequence count. A phase delta is not a serving speedup.
- Under Collective, select A or B and press N to cycle through up to 32
  matched operations in the representative step, ordered by duration spread.
  The view shows member streams, correlation IDs and preceding same-stream
  kernels. Click a member and follow it into the binned timeline. Group order
  and the shortest-duration estimate are heuristics. They cannot establish a
  causal edge or identify the responsible rank.
- Open source events from a selected time interval or collective member.
  Select another rank to browse its trace. The event list shows microseconds
  relative to the start of the representative step, including earlier events
  with negative times. Search by kernel name, page through a graph launch,
  step along the same stream with the arrow keys and return with Esc.
  Collective links cover every match in this representative step, including
  those outside the top 32. A shared launch is not an execution dependency.
- The server lazily indexes GPU events, runtime launches, CPU ops and annotations
  using temporary SQLite storage for up to four rank files. Only selected fields
  are indexed. An event ID is the zero-based event-object ordinal within one
  version of a rank file. Refresh the comparison after any trace file changes.
- Select evidence while the chat pane is open and enter a question to prepare
  an Agent draft. The main Agent UI handles submission and approvals.
- **English / 中文** at the right end of the header switches the language of every page
  without a reload. The code keeps its Chinese texts; `public/english.js` holds the
  English ones. `npm test` in `frontend/` lists texts without a translation.
- A **Collection** holds runs of one model on one machine. Create it from
  **并行配置推荐**, with or without runs, and add more at any time. Recommendations
  compare runs of one collection only. Its layouts come from three places: all layouts of
  the chosen GPU counts, all layouts of the machine, or your own TP, PP, DP and EP. VAP
  leaves out what the attention heads or layers of the model do not allow and marks what
  the collection already has. Chosen layouts go into the list first; nothing runs before
  **运行**. Layouts whose
  weights do not fit are marked and left out. Three failures in a row pause the rest,
  except those of configurations that do not fit or that vLLM refuses.
- **并行配置推荐** compares the measured configurations of one collection against
  editable limits for the first token (TTFT) and every further token (TPOT). The map
  shows the best measured layout for every pair of limits; drag the point to change them.
  P50, P90 or P99 sets how many requests must keep both. P99 depends on the few slowest
  requests, so prefer P90 unless a run has many. Nothing is interpolated. The frontier
  chart keeps every configuration that no other beats in TTFT, TPOT and goodput together.
  Click a row to see how far it is from what the hardware
  allows. The limit takes the work from the model and the requests, and the speed from
  healthy cards and links of this machine as measured by its hardware test; no kernel
  time and no forecast is used. The measured parts come from the trace of the row itself.
  The page needs that trace, a hardware test, and a traced TP run with the same
  concurrency and settings, which only tells the matrix sizes. Parts without a sound
  limit, such as the experts, say so.
  Exchanges of vLLM have no name in a trace. VAP reads from the log how replicas share
  their experts and names the exchanges only if their number fits the decode steps.
  `vap/analysis/parallel/exchange.py` lists the known ways; add new ones there.
  Changes apply to the current workload until switching workloads or reloading.

### Trace scaling and per-call investigation

In **性能分析** open **扩展偏差** from a single run or a comparison. For a
single target, select a smaller calibration run (TP1 is valid). This reads
existing traces via the comparison endpoint. The phase chart uses the existing
pure-TP compute scaling model. The lower panel operates on one representative
step, with conditional linear references only for matched GEMM or attention
calls. Kernel shapes and sharding still need verification.

Use **设置固定项** to keep confirmed unsharded calls at the calibration duration.
Inspect compute by kernel name or communication by collective and occurrence.
The aggregate only compares covered calls. The optional Ring estimate needs the
full message size, effective link bandwidth and per-step latency.

Choose a rank and open **Kernel 性能归因** for file-wide same-name distributions,
overlap, launch geometry and neighbors. **跨 Rank 对比** also opens this view
from a target source event or a critical-path call. The representative scope of
the investigation endpoint derives group members from the versioned trace.
Inferred peers, modeled wait and hypothetical path reductions are diagnostic
clues only.

### Automated screening in Analysis findings

Choose a phase and open **分析发现**. Switch between A and B or filter by rule.
The screen scans all retained steps of that phase in the engine selected by
the existing attribution pipeline. For data-parallel captures this covers the
first engine, not a comparison of replicas. Signals do not require synchronized
device clocks. They cannot establish a causal edge or an end-to-end speedup.

| Signal | Default screening rule | Evidence |
| --- | --- | --- |
| Collective wait | Longest minus shortest duration at least 20 us and 25% of the longest duration | Both endpoints of the peak spread, with rank and event IDs |
| Compute imbalance | The highest compute time within a complete TP group exceeds the other ranks' median by at least 20 us and 10% | Per-step compute occupancy including overlap and excluding copies, plus a longest kernel example |
| Exposed communication | Matched communication outside compute at least 20 us and 10% of step duration, with at most 20% covered | Local interval unions prevent double counting. Check dependencies before expecting overlap. |
| Preceding kernel | For a wait signal, all members have the same named immediate same-stream compute predecessor. The largest duration exceeds the others' median by at least 5 us and 25%. | Select the preceding kernel on each rank or toggle to its following collective. Check shapes and actual per-rank work. |

Rules are heuristics in vap/analysis/diagnostics.py. A repeated signal needs
at least three hits and half the phase's retained steps. Each signature counts
at most once per step. Wait signatures group by operation, communicator,
ordinal and element count when available. The longest member can change.
Exposure groups by TP group and uses the largest local value. Compute and
predecessor signatures include the peak rank. All members above their own peer median by the configured thresholds are highlighted in the peak step. Peak values are single observations,
not additive losses. Results retain up to 128 signatures per rule and phase,
with three per rule on the first page. The reported total includes truncated
signatures. Markdown and agent summaries use a shortlist.

Click a source button to inspect the actual peak step, including events
outside the representative timeline. Esc returns to the filtered findings.
Use the citation button to add evidence to a draft. Inferred groups, clock
ambiguity, legitimate routing imbalance and different input shapes require
review before attributing a regression.

Choose **调查 Kernel** on a same-stream predecessor signal for a read-only
investigation. The agent tool `investigate_kernel(run_dir, phase, rank, event_id)`
uses the peak source from screening and a current attribution cache. The
workspace also requires the trace version. It matches peers by recorded
file event IDs, checks stream order, and reports a clipped union of overlapping
GPU intervals on other streams. Each positive-duration occurrence with any
overlap counts once. Medians cover positive-duration events of the same name
and category across the full rank file, including other phases. Missing stream
IDs or multiple devices in one file disable concurrency estimates. Missing
launch fields stay unknown. Shared and graph launches cannot supply individual
kernel geometry. Only numeric grid, block and shared-memory fields are kept.

The optional A/B reference requires a unique screened candidate with matching
operation, dimension, ordinal, member ranks and kernel name. It compares
file medians, not synchronized individual steps. Equal names and rank IDs
do not establish equal shapes, work, or physical devices. Check the original
events and use **加入对话** to attach findings without submitting a question.

### Triton autotuning consistency

After a successful profiled workload, VAP scans fresh vLLM AOT worker caches
before removing the containers. The probe uses CPU only and does not launch
another inference run or collect GPU counters. It requires Python and
`timeout` in the container. It reads the ROCm vLLM cache layout
`$VLLM_CACHE_ROOT/torch_compile_cache/torch_aot_compile/<build>` and
skips pre-existing model files, symlinks and unsupported formats. Each
worker cache file is limited to 256 MiB and the scan to 20 seconds per
container. Probe failures do not fail the workload.

The optional `autotune.json` beside the profile directory contains only
rank identities, kernel names, code object digests, numeric settings and
provenance. The report is bound to the selected trace file version. Look under
**分析发现 → 调优缓存** for the run-wide summary and **调查 Kernel → 调优缓存**
for the selected peers. The same evidence is available through the analysis
tools and the evidence draft. If the snapshot is absent or stale, the UI
leaves the cache association unknown.

To inspect a retained build separately, run the offline CLI. Omit
`--kernel` for the full list of differences. The command reads literal
archive records without unpickling objects or loading GPU code.

```sh
python -m vap.analysis.autotune --build "$VLLM_AOT_BUILD" --kernel triton_poi_fused_add_2.kd
```

The scan pairs embedded Triton metadata and AMD code objects within the
same cache key. It joins Inductor `.best_config` records by
`triton_cache_hash`. Missing tuning data leaves only the recorded compile
metadata. Conflicts and multiple candidates are never resolved by guessing.
Replica groups are reported separately. Automatic event association is
disabled when the DP replica is uncertain. A name can span several shapes
and code paths. Verify the actual dispatch, input shape and token count
before attributing a slowdown to a cached configuration.

### TP barrier impact in retained steps

Open **分析发现 → TP 通信前驱** to rank up to 32 kernel and TP group
pairs per phase. Select a sample to inspect each rank and jump to its
following All-reduce. **调查 Kernel** compares one collective position
with all eligible positions for that name. Its A/B view reports observed
GPU step times separately from modeled local shifts.

For every matched TP All-reduce, look for a same-name immediate compute
predecessor on each rank. Require the previous collective ordinal to be
another matched TP All-reduce on the same streams. Reject broken chains
and concurrent GPU work overlapping the predecessor. Membership may be
inferred. `seen` counts matched same-name candidates before these checks.
`eligible` counts accepted positions, including those without a wait signal.

For each rank, set a cut equal to the excess above the other ranks' median
if it reaches both 5 µs and 25%, otherwise zero. Apply cuts simultaneously.
For rank-local intervals x, compute `max(x) - max(x - cut)` twice.

- Use the interval from the previous collective end to the current start,
  assuming aligned previous finishes.
- Use the negative current collective duration, assuming aligned current
  finishes and fixed transfer time.

Take the smaller shift per position before summing within a kernel and TP
group. Divide by **all** retained steps, including steps contributing zero.
Missing coverage is reported separately. With no eligible observations the
estimate is unavailable. The percentage uses mean GPU step duration for
the same ranks. The model assumes equal work and fixed gaps. It cannot
establish the full critical path or end-to-end savings. Do not sum across
kernels or TP groups.

The API exposes `diagnostics.impact` for each phase and `impact.slot`
and `impact.kernel` for applicable investigations. Only trace-matched,
uniquely linked cache entries with the same recorded fields on all peers
can form settings groups. Their observed means can guide a controlled
configuration replay. They do not establish which binary ran or the
causal cost of a tuning choice.

### Review A/B changes and representative GPU paths

In **关键路径 → 回退分解**, each bar is the raw change in one exclusive
time category, B minus A, even when the scaling report uses an ideal baseline.
Use the reported unit and check that both workloads are comparable. The
residual covers rounding. Raw kernel and collective drill-downs can overlap.
They provide context and must not be added to the exclusive bars.

In **依赖与试算**, select a synchronization point, rank and event. Select
one call, calls of the same name and category on one rank, or all such calls.
The slider shortens the selected work in the displayed step. The white lines
mark trial arrivals. Follow the propagation buttons to inspect another
synchronization point and start a new simulation there. **源事件** opens
the original GPU event and any correlation-linked runtime or CPU evidence.
**查看路径** returns to the modeled segment for an included event.

The graph compresses consecutive events and gaps on each stream into an edge.
Each matched TP All-reduce, All-gather or Reduce-scatter joins its participants
at the latest arrival plus the shortest member duration. Rank-local step
origins coincide. Unmatched communication durations stay fixed. Other streams
run independently. The sink is the last included GPU event, excluding any
tail before the next step. Reverse propagation gives segment slack. Equal
longest paths can have zero slack simultaneously. The browser recomputes
the longest path for every trial, allowing the limiting rank to change.

Coverage, endpoint disagreement and differences from the communication
duration proxy help identify unreliable assumptions. No CPU launch dependency
or unrecorded synchronization is inferred. A repeated name may span multiple
shapes. Trial gains are conditional model results for one sampled step.
They cannot predict throughput or identify a root cause by themselves.
A cycle, overlapping events in one stream or exceeding model limits
(50,000 events, 2,048 matched collectives, 4,096 unique local event names)
disables the model while keeping the comparison usable.

Run the Python suite with `python -m unittest discover -s tests` and the
interactive model checks with `node tests/critical_model.cjs`.

## Analyze a TP sweep offline

Use `vap scaling analyze` to compare repeated single-node TP runs with fixed-length
random requests. It reads existing files without launching vLLM or a GPU job.

```sh
vap scaling analyze --manifest sweep.json --out report \
    --ttft-s 2 --tpot-ms 50 --attainment 0.95
```

Omit all three goal options for descriptive results. This example requires
95% of requests in **every** repeat to meet both latency limits. The first
token limit is in seconds and the per-output-token limit in milliseconds.

### Input

Paths in a JSON manifest are relative to its directory. Label the GPU model
and link topology in `hardware`. Use the same repeat ID across TP sizes for a
given sweep pass. Use unique run IDs. An optional trace row supplies an
independent decode window without adding another timing measurement.

```json
{
  "schema_version": 1,
  "hardware": "W7900 PCIe",
  "revision": "model-revision",
  "runs": [
    {"id": "a1", "dir": "runs/tp1-first",  "repeat": 1},
    {"id": "b1", "dir": "runs/tp2-first",  "repeat": 1},
    {"id": "b2", "dir": "runs/tp2-second", "repeat": 2},
    {"id": "a2", "dir": "runs/tp1-second", "repeat": 2},
    {"id": "d1", "dir": "runs/tp1-trace", "role": "trace"},
    {"id": "d2", "dir": "runs/tp2-trace", "role": "trace"}
  ]
}
```

- Timed runs need `config.json`, detailed `vllm_bench.json` and the profiler-off
  completion marker in `vap_log.txt`. If present, `run_status.json` must show
  success. Optional `vllm_deploy.log` supplies KV and waiting samples. Use
  `config` or `bench` on a row to override the respective paths.
- Trace rows need a config and `vllm-profile/attribution/attribution.json`
  from `vap attribute analyze`. Set `attribution` explicitly to use another
  path or attach analysis to a timed run. Provide one representative steady
  decode window per layout to get a phase comparison.
- A row can override `hardware` or `revision`. The reader groups matching
  model, revision, hardware label, workload, container and deployment settings
  excluding TP degree and device selection. Verify physical placement and
  image contents separately. Different concurrency limits form separate groups.
- For legacy scans use `--manifest tp_vap_runs.tsv --hardware "W7900 PCIe"`.
  The TSV has name, log_dir, rc, seconds and bench_json columns. Names end in
  `_p1_tp2_c64` (repeat 1, TP2, concurrency 64) or `_d_tp2_c64` (decode trace).
  The reader uses sibling `tp_vap_configs/<name>.json`, optionally archived
  `tp_bench/<name>.json`, and `tp_attr/<name>/attribution.json` for trace rows.
  For relocated logs, pass `--log-root DIR` containing one subdirectory per
  name or log_dir. Legacy viewer exits 130 and orphan records require both
  benchmark completion markers and viewer startup evidence.

### Results

Open `index.html` for the decision and expandable evidence. Use `summary.md`
in an issue and `scaling.json` for automation. The command returns 1 if any
input was rejected, 2 for invalid arguments or a malformed manifest. An
unmet goal is a valid result. Inspect `groups[].status` and `blocked` before
using a recommendation. Existing reports in the output directory are replaced.

Each eligible TP size must have at least two complete, distinct repeats with
the same repeat IDs across the group. TPOT uses (latency − TTFT) divided by
the actual output length minus one. Missing latency pairs or a single output
token prevent joint selection. Required TTFT is the lowest first-token limit
that would pass all repeats at fixed TPOT and attainment. The frontier uses
mean throughput per GPU and worst-repeat TTFT P95. The minimum GPU count
covers tested layouts only and assumes no minimum throughput requirement.

The report compares throughput to proportional scaling from the smallest
eligible TP and between adjacent eligible layouts. KV pressure counts waiting
requests coinciding with at least 90% KV usage at sampled times. Log windows
are estimated from benchmark end time and duration. Check the server clock
and use a fixed-capacity experiment to test a capacity hypothesis. For equal
mean active sequence counts, the decode reference scales compute while
keeping baseline overhead fixed. Verify context lengths and execution paths
before interpreting deviations. These samples cannot establish causal savings
or maximum sustainable arrival rate.

## Configuration Notes

The web UI does not overwrite the original config when starting a run. It sends the current form data to the backend, which creates a temporary config file under `~/.vap/tmp/configs/` for that run.

The deploy and benchmark `--host` / `--port` values should stay consistent. The UI keeps these fields synchronized automatically.

`vllm_deploy_cfg` and `vllm_bench_cfg` are open-ended CLI argument maps, not
fixed parameter allowlists. The documented fields are examples; users can add
any option supported by the vLLM version in the selected image through the UI
key/value editor. VAP validates safe command construction, while vLLM validates
the option semantics.

`profiler_cfg.enable` (default `true`) starts Torch Profiler independently of
benchmark. `profiler_cfg.tensorboard_port` controls TensorBoard when profiling
is enabled. Perfetto Trace Processor
uses local port `9001`. If that optional port is unavailable, validation shows a
warning, profiling continues, and only automatic Perfetto visualization is
skipped. Clicking the Perfetto button then offers a direct trace download and a
link to `https://ui.perfetto.dev/` for manual import.

With profiling enabled, VAP first measures throughput and latency with the
profiler off (`vllm_bench.log`) and then captures a trace with a different
seed (`vllm_bench_profile.log`). On a machine selected by `host`, the capture
load ends and vLLM stops as soon as every rank has written its trace. Set
`profiler_cfg.profile_num_prompts` to
override `--num-prompts` only for trace capture. Shorter captures can change
the workload and may miss steady state. The optional `profiler_cfg.two_pass`
flag, when true, requires profiling to be enabled. Leaving it false preserves
the default workflow. Neither field is passed to `vllm serve`.

The attribution report (`attribution.html`, `vap attribute analyze`) also lists
communication that is active on two or more streams of the same GPU at the same
time, and compares each collective's median duration alone against while another
stream communicates. It is a per-trace observation: a ratio above 1 shows that
time grew during overlap, not by itself what caused it. The 11 exclusive time
categories are unchanged. `skills/TorchProfilerTraceSkill/runner.py --run-dir
<run> --attribute` prints the same attribution as JSON without `trace_processor`.

Configuration is strict: unknown fields, invalid ports, mismatched deploy/benchmark endpoints, and unsafe CLI values are rejected by both the UI and CLI. Distributed runs use `distributed_cfg.enable` plus worker SSH. Clock Probe defaults to hardware mode. At run time the first configured Ray worker is the PTP grandmaster; the Ray head and remaining workers are slaves. Each Clock Probe actor is bound to the exact NIC/PHC selected for its `ptp4l` sidecar.

VAP safely quotes deploy, benchmark, and profiler arguments before invoking the fixed shell wrapper used for log redirection.

## Security Warnings

VAP currently keeps the existing profiling-compatible Docker behavior:

- host networking;
- `SYS_ADMIN` and `SYS_PTRACE` capabilities;
- `seccomp=unconfined`;
- ROCm device mounts (`/dev/kfd` and the configured `/dev/dri` nodes).

The UI and CLI display a warning instead of blocking these settings. Run only trusted images, models, configs, and model repositories.

The Web UI also listens on all network interfaces by default. It requires the
session token but does not provide TLS; use a firewall or explicitly pass
`--host 127.0.0.1` on untrusted networks.

The example config still includes `--trust-remote-code` for compatibility. This allows model repository code to execute inside the elevated VAP container. Remove the option unless the model source is trusted.

Runtime config and temporary config files are stored with private permissions. Temporary run configs older than seven days are removed when a new temporary config is created.

## Trace Fusion Attribution

Multi-rank PyTorch JSON trace fusion is built into VAP and uses only the Python standard library. Its implementation is adapted from AMD-AGI TraceLens `TraceFuse` at commit `2eae9b056b3db46656bda030499ec6d4e1310ea4`, under the MIT License. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Agent Chat

The Agent panel is a Hermes-style VAP tool agent specialized for vLLM profiling. It starts by asking which model you want to profile, then guides you through model paths, Docker/GPU settings, tensor parallel size, benchmark shape, profiler options, validation, and final run approval. It uses an AMD OpenAI-compatible endpoint for reasoning, but VAP operations are exposed through explicit backend tools instead of UI automation.

See [Agent and Skills](AGENT_GUIDE.md) for why the Agent exists, its tools,
approval boundaries, and the TorchProfilerTraceSkill workflow.

Configure the subscription key before starting the server:

```bash
export VAP_LLM_SUBSCRIPTION_KEY="..."
export VAP_LLM_BASE_URL="https://llm-api.amd.com/OpenAI"
export VAP_LLM_MODEL="gpt-6-luna"
export VAP_AGENT_MAX_TOOL_ROUNDS=8
vap start
```

If `VAP_LLM_SUBSCRIPTION_KEY` is not set, the Agent tab shows a centered unlock form. Enter the subscription key there; the backend validates it with the LLM API and stores it only in the current server process memory.

The agent can call read-only and safe tools for config, run status, logs, validation, port checks, and resource checks. Actions that affect running processes, such as `start_run` and `stop_run`, require explicit approval in the Agent panel before the backend executes them.

The VAP tool registry is kept separate from the LLM client so the same tools can later be exposed through MCP or a Hermes Agent bridge.

## Generated Files

Runtime state is generated under `~/.vap/`:

- `~/.vap/config.json`
- `~/.vap/logs/`
- `~/.vap/tmp/configs/`
- `~/.vap/bin/`
- `~/.vap/perfetto-home/`

These files are run artifacts and can be deleted when they are no longer needed.

`vap clean` only removes the configured VAP log directory and refuses arbitrary filesystem paths.
