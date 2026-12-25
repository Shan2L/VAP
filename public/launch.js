"use strict";
if (new URLSearchParams(location.search).has("token"))
  history.replaceState(null, "", location.pathname + location.hash);
const $ = (id) => document.getElementById(id),
  clone = (x) => JSON.parse(JSON.stringify(x)),
  str = (x) => JSON.stringify(x, null, 2);
async function api(path, body) {
  const res = await fetch(
    path,
    body === undefined
      ? { cache: "no-store" }
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const data = await res.json().catch(() => null);
  if (res.status === 401) location.reload();
  if (!res.ok || data == null)
    throw Error(
      data?.message || data?.error || "请求失败 · HTTP " + res.status,
    );
  return data;
}
async function main() {
  const [server, live] = await Promise.all([api("/api/config"), api("/api/fabric")]);
  const modes = {
    manual: ["手动", "沿用原有窗口，预检前启动采集。步数按引擎迭代计，0 步上限表示不限。"],
    prefill: ["Prefill", "从正式请求开始采集，优先观察首批输入。连续调度时输入也可能出现在 Mixed。"],
    decode: ["Decode", "从正式请求开始计步，跳过首批输入。请根据输入长度调整跳过步数，保留足够的输出 tokens。"],
    mixed: ["Mixed", "仅采集轮按下方速率错开发送请求。建议并发、请求数和输出长度均大于 1。是否混合由调度器决定。"],
    full: ["Full", "采集本轮所有正式请求，不限制步数。长负载可能产生很大的 Trace，建议先减少采集请求数。"],
  };
  const modeName = (p) => modes[p.capture_mode || "manual"]?.[0] || "手动";
  const initial = clone(server.config);
  const resetCluster =
    initial.distributed_cfg?.enable || initial.clock_probe_cfg?.enabled;
  initial.container_cfg.devices ??= [];
  initial.profiler_cfg.enable ??= true;
  initial.distributed_cfg ??= {
    enable: false,
    worker_nodes: [],
    ray_port: 6379,
    sshkey_path: null,
  };
  // Runs across several machines are frozen; one selected machine runs everything.
  initial.distributed_cfg.enable = false;
  initial.host ??= "";
  Object.defineProperty(live, "head", { get: () => cfg.host || "" });
  $("manyHosts").hidden = true;
  $("nodes").hidden = true;
  initial.clock_probe_cfg = {
    apply_clc_on_warning: false,
    mode: "hardware",
    required: false,
    ray_address: "auto",
    port: 31990,
    interval_ms: 100,
    hardware_interval_ms: 50,
    hardware_interface: null,
    hardware_phc_device: null,
    hardware_ptp_logs: {},
    ...initial.clock_probe_cfg,
    enabled: false,
  };
  const safe = (v) =>
    String(v ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  const glyphs = {
    terminal: "M4 5l7 7-7 7M13 19h8",
    folder:
      "M2 6a2 2 0 0 1 2-2h6l2 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2ZM3 10h18",
    rotate: "M3 4v6h6m12 10v-6h-6M4 10a8 8 0 0 1 15-2M20 14a8 8 0 0 1-15 2",
    connect:
      "M3 9a5 5 0 0 1 5-5h3M3 15a5 5 0 0 0 5 5h3M21 9a5 5 0 0 0-5-5h-3M21 15a5 5 0 0 1-5 5h-3M1 12h7l3-4 3 8 2-4h7",
    search: "M18 10a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5",
    tune: "M3 6h4m4 0h10M3 18h10m4 0h4M7 4h4v4H7zm6 12h4v4h-4z",
    trace: "M2 12h4l3-9 5 18 3-9h5",
    help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 3l-1 1v1m0 3v.1",
    undo: "M8 5l-5 5 5 5M3 10h11a6 6 0 0 1 6 6v3",
    download: "M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
    upload: "M12 15V3M7 8l5-5 5 5M4 16v4h16v-4",
    play: "M6 3l14 9-14 9z",
    box: "M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5m-9 5v10M7 5l9 5",
    right: "m9 5 7 7-7 7",
    container: "M2 5h20v14H2zM6 9v6m4-6v6m4-6v6m4-6v6",
    chip: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M2 9h3m-3 6h3M9 19v3m6-3v3M19 9h3m-3 6h3",
    flow: "M4 4h5v5H4zM15 15h5v5h-5zM7 9v8h8M15 4h5v5h-5zM9 6h6",
    magic:
      "M10 3c1 6 3 8 9 9-6 1-8 3-9 9-1-6-3-8-9-9 6-1 8-3 9-9zM19 1v6m-3-3h6",
    up: "M12 21V3M5 10l7-7 7 7",
    close: "M6 6l12 12M18 6 6 18",
    ok: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M7 12l3 3 7-7",
    warn: "M12 3 2 21h20zM12 9v4m0 4v.2",
    off: "M3 3h18v18H3z",
  };
  const icon = (k) =>
    '<svg width="16" height="16" viewBox="0 0 24 24" stroke="currentColor" fill="' +
    (k === "play" ? "currentColor" : "none") +
    '" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.65"><path d="' +
    glyphs[k] +
    '"/></svg>';
  document
    .querySelectorAll("[data-ico]")
    .forEach((t) => (t.innerHTML = icon(t.dataset.ico)));
  const pcb =
    '<svg class="pcb" viewBox="0 0 56 48" fill="none" stroke="currentColor" stroke-width="1.15"><rect x="6" y="2" width="44" height="44" rx="5" fill="#102529"/><g opacity=".65">' +
    Array.from(
      { length: 6 },
      (_, i) =>
        '<path d="M' +
        (15 + 5 * i) +
        " 3v7m0 28v7M7 " +
        (11 + 5 * i) +
        'h6m30 0h6"/>',
    ).join("") +
    '</g><rect x="13" y="9" width="30" height="30" rx="2" stroke-opacity=".5"/><path d="M18 14h20v20H18z" fill="currentColor" fill-opacity=".16"/>' +
    Array.from(
      { length: 4 },
      (_, i) =>
        '<path d="M' +
        (21 + i * 4) +
        " 17v14M21 " +
        (17 + i * 4) +
        'h14" opacity=".6"/>',
    ).join("") +
    '<rect x="24" y="20" width="8" height="8" fill="currentColor"/></svg>';
  let cfg = clone(initial),
    pool = [...cfg.container_cfg.devices],
    historyStack = [],
    notice,
    applyAction;
  const aliases = {
    tp: ["-tp", "--tensor-parallel-size"],
    pp: ["-pp", "--pipeline-parallel-size"],
    dp: ["-dp", "--data-parallel-size"],
    ep: ["-ep", "--enable-expert-parallel"],
  };
  const fields = {
    model: ["model_cfg", "model_name"],
    name: [null, "run_name"],
    cc: ["vllm_bench_cfg", "--max-concurrency"],
    prompts: ["vllm_bench_cfg", "--num-prompts"],
    input: ["vllm_bench_cfg", "--random-input-len"],
    output: ["vllm_bench_cfg", "--random-output-len"],
    profile: ["profiler_cfg", "enable"],
  };
  const names = {
    tp: "张量并行 TP",
    pp: "流水线并行 PP",
    dp: "数据并行 DP",
    ep: "专家并行 EP",
    input: "输入 tokens",
    output: "输出 tokens",
    cc: "并发上限",
    prompts: "请求总数",
    profile: "Torch Profiler",
    model: "模型 ID",
    name: "实验名",
  };
  function val(id, c = cfg) {
    const d = c.vllm_deploy_cfg;
    if (aliases[id]) {
      let k = aliases[id].find((k) => Object.hasOwn(d, k));
      return id === "ep" ? !!k : k ? Number(d[k]) : 1;
    }
    let [section, key] = fields[id];
    return (section ? c[section] : c)[key];
  }
  function put(c, id, v) {
    if (aliases[id]) {
      const d = c.vllm_deploy_cfg,
        ks = aliases[id],
        k = ks.find((x) => Object.hasOwn(d, x)) || ks.at(-1);
      for (const key of ks) delete d[key];
      if (id === "ep") {
        if (v) d[k] = null;
      } else d[k] = v;
    } else {
      const [section, key] = fields[id];
      (section ? c[section] : c)[key] = v;
      if (id === "profile" && !v) c.profiler_cfg.two_pass = false;
    }
  }
  const count = (c) => val("tp", c) * val("pp", c) * val("dp", c);
  function runName(c = cfg) {
    const model = String(val("model", c) || "")
      .replace(/\/+$/, "")
      .split("/")
      .at(-1);
    const par =
      ["tp", "pp", "dp"]
        .map((k) => (val(k, c) > 1 ? k + val(k, c) : ""))
        .join("") || "tp1";
    const size = val("tp", c) * val("dp", c);
    return String(c.run_name ?? "{model}_{parallel}")
      .replaceAll("{model}", model)
      .replaceAll(
        "{parallel}",
        par + (val("ep", c) && size > 1 ? "ep" + size : ""),
      )
      .replace(/[^A-Za-z0-9._-]+/g, "-")
      .replace(/^[-._]+|[-._]+$/g, "")
      .slice(0, 80)
      .replace(/[-._]+$/, "");
  }
  function flash(t) {
    $("toast").textContent = t;
    $("toast").hidden = false;
    clearTimeout(notice);
    notice = setTimeout(() => ($("toast").hidden = true), 2800);
  }
  function validShape(c) {
    if (c?.distributed_cfg?.enable || c?.clock_probe_cfg?.enabled)
      throw Error(
        "当前启动页仅支持单节点。请关闭 distributed_cfg.enable 和 clock_probe_cfg.enabled 后重试。",
      );
    if (
      !c ||
      ![
        "model_cfg",
        "container_cfg",
        "vllm_bench_cfg",
        "vllm_deploy_cfg",
        "profiler_cfg",
      ].every((k) => c[k] && typeof c[k] === "object" && !Array.isArray(c[k]))
    )
      throw Error(
        "请提供包含模型、容器、部署、压测和采集参数的完整 VAP JSON。",
      );
    if (
      c.container_cfg.devices != null &&
      !(
        Array.isArray(c.container_cfg.devices) &&
        c.container_cfg.devices.every((d) => typeof d === "string")
      )
    )
      throw Error("设备列表应为路径数组。");
    // Older saved plans omit the switch. Match ProfilerConfig.enable.
    c.profiler_cfg.enable ??= true;
    if (!Array.isArray(c.distributed_cfg?.worker_nodes ?? []))
      throw Error("worker_nodes 需要数组。");
  }
  function commit(
    c,
    {
      update = true,
      poolReset = false,
      plan = null,
      head = null,
      inline = false,
      merge = false,
    } = {},
  ) {
    validShape(c);
    if (!merge && (str(cfg) !== str(c) || poolReset || plan || head)) {
      historyStack.push({ cfg, pool, plan: clone(perHost), head: host() });
      if (historyStack.length > 60) historyStack.shift();
    }
    const oldConfig = cfg;
    if (head !== null && head !== host()) {
      $("host").value = head;
      forget();
    }
    if (plan) perHost = Object.assign(Object.create(null), clone(plan));
    if (target(c) !== target(cfg) || plan) {
      const valid = nodes(c);
      for (const h of Object.keys(perHost))
        if (!valid.includes(h) || valid.length < 2) delete perHost[h];
    }
    cfg = c;
    const ds = c.container_cfg.devices || [];
    pool = poolReset ? [...new Set(ds)] : [...new Set([...pool, ...ds])];
    invalidate(oldConfig, c);
    if (inline) refreshInline();
    else draw(update);
  }
  function change(id, value, options) {
    let next = clone(cfg);
    put(next, id, value);
    commit(next, { update: false, ...options });
  }
  function status(c) {
    const d = c.vllm_deploy_cfg,
      b = c.vllm_bench_cfg,
      g = c.container_cfg.devices || [],
      n = count(c),
      max = Number(d["--max-model-len"]),
      total = +val("input", c) + +val("output", c);
    let invalid = [],
      tips = [];
    if (
      !String(c.model_cfg.model_name || "").trim() ||
      !c.model_cfg.model_path ||
      !c.container_cfg.image_name ||
      !c.container_cfg.image_tag
    )
      invalid.push("请补齐模型、路径和镜像");
    if (
      !/^[a-zA-Z0-9._-]*$/.test(
        String(c.run_name ?? "")
          .replaceAll("{model}", "")
          .replaceAll("{parallel}", ""),
      ) ||
      String(c.run_name ?? "").length > 80
    )
      invalid.push("实验名仅支持英文、数字、._- 及内置占位符，最多 80 字符");
    const pos = (x) =>
      Number.isInteger(+x) && +x > 0 && +x <= Number.MAX_SAFE_INTEGER;
    for (let k of ["tp", "pp", "dp"])
      if (
        !pos(val(k, c)) ||
        aliases[k]
          .filter((x) => Object.hasOwn(d, x))
          .some((x) => +d[x] !== val(k, c))
      )
        invalid.push(k.toUpperCase() + " 配置无效或别名冲突");
    if (!g.length && ready()) invalid.push("请先选择空闲设备");
    if (new Set(g).size !== g.length || g.some((p) => !p.startsWith("/")))
      invalid.push("设备路径重复或缺少绝对路径");
    if (c.distributed_cfg?.enable) {
      if (!c.distributed_cfg.worker_nodes?.length)
        invalid.push("多机模式需要 worker 节点");
      tips.push("多机配置需在目标节点核实资源与时钟");
    }
    if (
      g.length &&
      ((!c.distributed_cfg?.enable && n > g.length) || val("tp", c) > g.length)
    )
      invalid.push("并行配置与选中卡数不匹配，当前选择 " + g.length + " 卡");
    if (
      !d["--host"] ||
      d["--host"] !== b["--host"] ||
      d["--port"] !== b["--port"] ||
      !pos(d["--port"]) ||
      d["--port"] > 65535
    )
      invalid.push("部署与压测的地址或端口不匹配");
    if (!["cc", "prompts"].every((k) => pos(val(k, c))))
      invalid.push("并发和请求数应为正整数");
    if (b["--dataset-name"] === "random") {
      if (!["input", "output"].every((k) => pos(val(k, c))))
        invalid.push("输入输出长度应为正整数");
      if (max && total > max)
        invalid.push("输入与输出长度之和超过最大上下文 " + max);
    }
    if (+val("prompts", c) < +val("cc", c))
      tips.push("请求总数小于并发上限，实际并发会受限");
    if (c.profiler_cfg.enable && c.profiler_cfg.profiler !== "torch")
      tips.push("其他 Profiler 后端请在目标环境检查");
    if (
      c.profiler_cfg.enable &&
      !["delay_iterations", "max_iterations"].every(
        (k) =>
          Number.isInteger(+(c.profiler_cfg[k] ?? 0)) &&
          +(c.profiler_cfg[k] ?? 0) >= 0,
      )
    )
      invalid.push("采集步数应为非负整数");
    if (c.profiler_cfg.enable && c.profiler_cfg.capture_mode === "mixed" &&
        (val("cc", c) < 2 || (c.profiler_cfg.profile_num_prompts || val("prompts", c)) < 2 ||
        (b["--dataset-name"] === "random" && val("output", c) < 2)))
      invalid.push("Mixed 需要至少 2 个并发、2 个请求和 2 个输出 tokens");
    if (c.profiler_cfg.two_pass && !c.profiler_cfg.enable)
      invalid.push("two_pass 要求开启采集");
    if (ready()) invalid.push(...constraints(c));
    return { invalid, tips, n, total, max };
  }
  let planTimer = null;
  // Only discovery and parallelism changes can change device eligibility.
  let devicesBlocked = true;
  function updateActions(check, hasModel) {
    const invalid = check.invalid.length > 0;
    $("prepare").disabled =
      devicesBlocked || invalid || custom() || switchingHead();
    $("export").disabled =
      !custom() &&
      (invalid || !val("model") || (ready() && !hasModel) || probing);
  }
  function refreshInline() {
    const check = status(cfg),
      model = current();
    $("undo").disabled = !historyStack.length;
    $("dirty").hidden = str(cfg) === str(initial) && !custom();
    updateActions(check, !!model);
    if (!model || custom()) return;
    $("name").title = runName() || "按时间命名";
    clearTimeout(planTimer);
    planTimer = setTimeout(flushPlan, 150);
  }
  function flushPlan() {
    if (planTimer === null) return;
    clearTimeout(planTimer);
    planTimer = null;
    if (current() && !custom()) renderPlan(status(cfg));
  }
  function renderPlan(check) {
    tell([...check.invalid, ...check.tips].join("；"), check.invalid.length ? "bad" : "tip");
  }
  function tell(text, tone = "") {
    $("notice").innerHTML = text &&
      '<span class="' + tone + '" title="' + safe(text) + '">' + safe(text) + "</span>";
  }
  function draw(update = true) {
    clearTimeout(planTimer);
    planTimer = null;
    const c = cfg,
      g = c.container_cfg.devices || [],
      p = c.profiler_cfg,
      b = c.vllm_bench_cfg,
      multi = c.distributed_cfg?.enable,
      check = status(c);
    if (update) {
      for (let k of Object.keys(fields))
        if (k !== "profile" && k !== "model")
          $(k).value = val(k) ?? (k === "name" ? "{model}_{parallel}" : "");
    }
    $("imageText").textContent =
      c.container_cfg.image_name + ":" + c.container_cfg.image_tag;
    $("env").title = $("imageText").textContent;
    $("nodeText").textContent = multi ? "多机 · Ray" : "单机 · Docker";
    $("name").title = runName() || "按时间命名";
    $("undo").disabled = !historyStack.length;
    $("dirty").hidden = str(c) === str(initial) && !custom();
    $("input").disabled = $("output").disabled =
      b["--dataset-name"] !== "random";
    $("ep").setAttribute("aria-checked", val("ep"));
    $("epVal").textContent = val("ep") ? "EP " + val("tp") * val("dp") : "关闭";
    $("profile").setAttribute("aria-checked", !!p.enable);
    $("profSub").textContent = p.enable
      ? "独立计时与采集"
      : "仅运行基准计时";
    $("capture").textContent = p.enable
      ? "采集目标 · " + modeName(p) + " · 跳过 " +
        (p.delay_iterations || 0) +
        " 步 · " +
        (p.max_iterations ? "采集 " + p.max_iterations + " 步" : "不限步数") +
        "　›"
      : "选择采集目标　›";
    const n = check.n;
    $("world").textContent =
      "TP " +
      val("tp") +
      " × PP " +
      val("pp") +
      " × DP " +
      val("dp") +
      " = " +
      n +
      " GPU";
    renderPlan(check);
    renderDiscovery(check, update);
  }

  function modal(title, body, fn, text = "应用修改") {
    $("drawer").classList.remove("expanded");
    $("drawerTitle").textContent = title;
    $("drawerBody").innerHTML = body;
    $("error").textContent = "";
    $("save").hidden = !fn;
    $("save").textContent = text;
    applyAction = fn;
    $("drawer").showModal();
  }
  document
    .querySelectorAll("[data-close]")
    .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
  $("save").onclick = () => {
    try {
      applyAction();
      $("drawer").close();
    } catch (e) {
      $("error").textContent = e.message;
    }
  };
  function jsonModal(title, body, data, fn) {
    modal(
      title,
      "<p>" +
        body +
        '</p><textarea id="json" aria-label="JSON" spellcheck="false"></textarea>',
      fn
        ? () => {
            const v = JSON.parse($("json").value);
            fn(v);
          }
        : null,
    );
    $("json").value = str(data);
    $("json").readOnly = !fn;
  }
  $("capture").onclick = () => {
    let p = cfg.profiler_cfg;
    const opts = {
      record_shapes: "记录张量形状",
      with_stack: "记录调用栈",
      with_memory: "记录显存",
      with_flops: "记录 FLOPs",
      use_gzip: "压缩文件",
    };
    modal(
      "Torch Profiler 采集",
      '<p>仅调整采集轮，基准计时不变。采集结束后按 Rank 检查实际阶段。</p>' +
        '<label>采集目标<select id="captureMode">' +
        Object.entries(modes).map(([key, [name]]) =>
          '<option value="' + key + '">' + name + '</option>'
        ).join("") +
        '</select></label><p id="captureHint" role="status"></p>' +
        '<div class="fields two"><label>跳过步数<input type="number" min="0" id="delay" value="' +
        safe(p.delay_iterations || 0) +
        '"></label><label>最大采集步数<input type="number" min="0" id="iters" value="' +
        safe(p.max_iterations || 0) +
        '"></label><label>采集请求数<input type="number" id="samples" placeholder="沿用基准请求数" min="1" value="' +
        safe(p.profile_num_prompts ?? "") +
        '"></label><label id="rateField">采集请求速率（请求/秒）<input id="mixedRate" type="number" min="0.001" step="any" value="' +
        safe(p.mixed_request_rate ?? 50) +
        '"></label></div><div class="fields two">' +
        Object.entries(opts)
          .map(
            ([k, v]) =>
              '<label style="flex-direction:row;align-items:center"><input style="width:16px;min-height:18px;accent-color:#70e9d0" id="' +
              k +
              '" type="checkbox" ' +
              (p["torch_profiler_" + k] ? "checked" : "") +
              ">" +
              v +
              "</label>",
          )
          .join("") +
        "</div>",
      () => {
        const c = clone(cfg),
          q = c.profiler_cfg;
        for (const k of ["delay", "iters", "samples"])
          if (!$(k).checkValidity() || (k !== "samples" && !$(k).value))
            throw Error("请检查步数与请求数");
        q.capture_mode = $("captureMode").value;
        if (q.capture_mode === "mixed") {
          if (!$("mixedRate").checkValidity() || !(+$("mixedRate").value > 0))
            throw Error("请填写有效的采集请求速率");
          if (val("cc") < 2 || (+$("samples").value || val("prompts")) < 2 ||
              (cfg.vllm_bench_cfg["--dataset-name"] === "random" && val("output") < 2))
            throw Error("Mixed 需要至少 2 个并发、2 个请求和 2 个输出 tokens");
          q.mixed_request_rate = +$("mixedRate").value;
        }
        if (q.capture_mode === "decode" && +$("delay").value < 1)
          throw Error("Decode 需要至少跳过 1 步");
        if (q.capture_mode !== "manual") q.enable = true;
        q.delay_iterations = +$("delay").value;
        q.max_iterations = +$("iters").value;
        q.profile_num_prompts = +$("samples").value || null;
        for (const k in opts) q["torch_profiler_" + k] = $(k).checked;
        commit(c);
      },
    );
    const mode = $("captureMode");
    const selected = Object.hasOwn(modes, p.capture_mode) ? p.capture_mode : "manual";
    mode.value = selected;
    const windows = {
      manual: [p.delay_iterations ?? 0, p.max_iterations ?? 0],
      prefill: [0, 16], decode: [12, 20], mixed: [0, 64], full: [0, 0],
    };
    windows[selected] = [p.delay_iterations ?? 0, p.max_iterations ?? 0];
    let previous = selected;
    function showMode() {
      const m = mode.value;
      $("captureHint").textContent = modes[m][1];
      $("rateField").hidden = m !== "mixed";
      $("mixedRate").disabled = m !== "mixed";
      $("delay").disabled = !["manual", "decode"].includes(m);
      $("iters").disabled = m === "full";
      [$("delay").value, $("iters").value] = windows[m].map(String);
      previous = m;
    }
    mode.onchange = () => {
      windows[previous] = [$("delay").value, $("iters").value];
      showMode();
    };
    showMode();
  };
  $("import").onclick = () => $("file").click();
  $("file").onchange = async (e) => {
    let f = e.target.files[0];
    if (!f) return;
    try {
      let v = JSON.parse((await f.text()).replace(/^\uFEFF/, ""));
      loadPlan(v);
      flash("已导入 " + f.name);
    } catch (err) {
      flash("无法导入 · " + err.message);
    }
    e.target.value = "";
  };
  $("batch").onclick = () => {
    if (ready() && (cfg.container_cfg.devices || []).length && !custom())
      sessionStorage.setItem("vap.batch.base", JSON.stringify(cfg));
    location.href = "/public/batch.html";
  };
  $("export").onclick = () => {
    if (custom()) {
      savePlan();
      return;
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([str(cfg) + "\n"], { type: "application/json" }),
    );
    a.download = (runName() || "vap") + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  };
  $("undo").onclick = () => {
    let old = historyStack.pop();
    if (old) {
      const prev = cfg,
        was = target(),
        oldRoots = pathsForModels();
      cfg = old.cfg;
      pool = old.pool;
      perHost = Object.assign(Object.create(null), old.plan);
      $("host").value = old.head;
      if (was !== target()) forget();
      else if (oldRoots !== pathsForModels()) {
        forgetModels();
        if (ready()) scan();
      } else invalidate(prev, cfg);
      draw();
    }
  };
  $("reset").onclick = () => {
    discardDraft();
    chooseTab("machine");
    forget();
    commit(clone(initial), { poolReset: true, plan: {} });
  };
  for (const id of ["tp", "pp", "dp"])
    $(id).onchange = () => change(id, +$(id).value);
  for (const id of ["ep", "profile"])
    $(id).onclick = () => change(id, !val(id));
  // A typing session is one undo step. The data must be current even if the
  // next click opens JSON or submits the form before the summary timer fires.
  for (const id of ["name", "input", "output", "cc", "prompts"]) {
    const field = $(id);
    let lastEdit;
    field.onblur = () => {
      lastEdit = undefined;
      flushPlan();
    };
    field.oninput = () => {
      const value =
        id === "name" || field.value === "" ? field.value : +field.value;
      if (val(id) === value) return;
      change(id, value, { inline: true, merge: lastEdit === cfg });
      lastEdit = cfg;
    };
  }
  const hosts = [live.head, ...(initial.distributed_cfg.worker_nodes || [])],
    roots = live.roots,
    GiB = 2 ** 30;
  $("host").value = live.head;
  $("mode").textContent = live.head || "未连接机器";
  for (let [id, arr] of [
    ["hosts", hosts.filter(Boolean)],
    [
      "headOptions",
      [...new Set([...(live.known || []).map((m) => m.host), ...live.machines])],
    ],
    ["roots", roots],
  ])
    $(id).innerHTML = arr
      .map((t) => '<option value="' + safe(t) + '"></option>')
      .join("");
  let conn = "",
    listKey = "",
    cards = [],
    models = [],
    probing = false,
    scanning = false,
    hostError = "",
    scanError = "",
    skipped = 0,
    stamp = 0,
    gpuToken = 0,
    modelToken = 0,
    first = true;
  // Typing a name changes nothing until it is connected.
  const host = (c = cfg) => c.host || "",
    destination = () =>
      $("host").value.trim().toLowerCase().replace(/^.*@/, "").replace(/\.$/, "").replace(/\.amd\.com$/, ""),
    switchingHead = () => !!destination() && destination() !== host(),
    nodes = (c = cfg) => [
      host(c),
      ...(c.distributed_cfg?.enable
        ? c.distributed_cfg.worker_nodes || []
        : []),
    ];
  const target = (c = cfg) =>
      str([
        nodes(c),
        !!c.distributed_cfg?.enable,
        c.distributed_cfg?.enable ? c.distributed_cfg.sshkey_path : null,
      ]),
    root = (c = cfg) => c.model_cfg.model_path || "",
    identity = (c = cfg) => str([nodes(c), root(c)]);
  const ready = () => !!conn && conn === target(),
    listed = () => ready() && listKey === identity();
  const current = (c = cfg) =>
    listed() && models.find((m) => m.name === val("model", c) && !m.missing);
  const available = () =>
    cards.filter((x) => x.state === "空闲").map((x) => x.path);
  function forgetModels() {
    modelSnapshot = [];
    $("filter").value = "";
    modelToken++;
    models = [];
    listKey = "";
    scanning = false;
    scanError = "";
    skipped = 0;
  }
  function forget() {
    clearResults();
    deviceSnapshot = [];
    gpuToken++;
    conn = "";
    cards = [];
    hostError = "";
    probing = false;
    forgetModels();
  }
  function invalidate(a, b) {
    if (target(a) !== target(b)) {
      forget();
      signing = null;
    }
    else if (root(a) !== root(b)) forgetModels();
  }
  function scope(group) {
    return {
      nodes: group,
      workers: nodes().slice(1),
      key: cfg.distributed_cfg?.enable
        ? cfg.distributed_cfg.sshkey_path || null
        : null,
    };
  }
  function request(kind, group = nodes(), path = root().trim()) {
    return api("/api/fabric/discover", { kind, root: path, ...scope(group) });
  }
  function verify(rows) {
    if (!Array.isArray(rows) || rows.length !== nodes().length)
      throw Error("未收到所有节点的响应");
    const issue = rows
      .map((x, i) => (x.error ? nodes()[i] + " · " + x.error : ""))
      .filter(Boolean);
    if (issue.length) throw Error(issue.join(" / "));
  }
  function mergeCards(rows) {
    const paths = [
      ...new Set(rows.flatMap((r) => r.gpus.map((g) => g.path))),
    ].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
    return paths.map((path) => {
      const data = rows.map((r) => r.gpus.find((g) => g.path === path));
      const state = data.some((g) => !g)
        ? "缺卡"
        : data.some((g) => !g.accessible)
          ? "无权限"
          : data.some((g) => g.used == null || !g.total)
            ? "未知"
            : data.some((g) => g.used > GiB)
              ? "占用"
              : "空闲";
      const worst = data
        .filter(Boolean)
        .sort((a, b) => b.used / b.total - a.used / a.total)[0];
      return { ...worst, path, state, data };
    });
  }
  let view = "map",
    rates = [],
    running = false,
    stopAfter = false,
    benchID = 0,
    activeEdge = null;
  function clearResults() {
    benchID++;
    rates = [];
    running = false;
    stopAfter = false;
    activeEdge = null;
    if (view === "speed") view = "map";
  }
  const failures = () =>
    nodes()
      .map((h, i) => ({ h, i, error: deviceSnapshot[i]?.error }))
      .filter((x) => x.error);
  async function probeNode(h, i, token) {
    try {
      if (gpuToken !== token) return;
      const [r] = await request("gpu", [h]);
      if (gpuToken !== token) return;
      if (!r || (!r.error && !Array.isArray(r.gpus)))
        throw Error("设备读取失败");
      deviceSnapshot[i] = r;
    } catch (e) {
      if (gpuToken === token) deviceSnapshot[i] = { error: e.message };
    }
    if (gpuToken === token) renderCluster();
  }
  let known = live.known || [],
    signing = null;
  function knownRow(name, facts) {
    const old = known.find((m) => m.host === name);
    known = [{ ...old, ...facts, host: name }, ...known.filter((m) => m !== old)];
  }
  async function signIn({ user = signing?.user || "", password = "", trust = "" } = {}) {
    forget();
    const token = gpuToken,
      name = host();
    signing = { user };
    probing = true;
    draw();
    let reply;
    try {
      reply = await api("/api/machine/sign-in", {
        host: name,
        user,
        password,
        trust,
        keep: $("siKeep").checked,
      });
    } catch (e) {
      reply = { failed: e.message, password: !!password };
    }
    if (token !== gpuToken) return;
    probing = false;
    if (reply.ok) {
      signing = null;
      if (reply.message) flash(reply.message);
      return connect(false, true);
    }
    hostError = reply.failed || "";
    signing = reply.trust || reply.password ? { user, ...reply } : null;
    draw();
    if (!signing) return;
    $("siUser").value = signing.user;
    $("siPassword").value = "";
    if (!signing.trust) $(signing.user ? "siPassword" : "siUser").focus();
  }
  $("signIn").onsubmit = (e) => {
    e.preventDefault();
    if (!signing || probing) return;
    signIn(
      signing.trust
        ? { trust: signing.trust }
        : { user: $("siUser").value.trim(), password: $("siPassword").value },
    );
  };
  $("siCancel").onclick = () => {
    signing = null;
    draw();
  };
  const ago = (seconds) => {
    const minutes = Math.floor((Date.now() / 1000 - seconds) / 60);
    if (minutes < 1) return "刚刚";
    if (minutes < 60) return minutes + " 分钟前";
    if (minutes < 1440) return Math.floor(minutes / 60) + " 小时前";
    return Math.floor(minutes / 1440) + " 天前";
  };
  let picks = [],
    cursor = -1,
    dropping = "";
  function machineRows() {
    const typed = switchingHead() ? destination() : "",
      fits = (name) => name.includes(typed),
      names = known.map((m) => m.host),
      used = known.filter((m) => fits(m.host)),
      others = (live.machines || []).filter((n) => !names.includes(n) && fits(n)),
      exact = [...names, ...(live.machines || [])].includes(typed);
    picks = [...used.map((m) => m.host), ...others];
    // An exact name comes first, so that Enter never takes a longer one.
    const fresh = typed && !exact && /^[a-z0-9_][a-z0-9_.-]{0,252}$/.test(typed);
    if (fresh) picks.push(typed);
    if (!typed) cursor = -1;
    else if (cursor < 0) cursor = exact ? picks.indexOf(typed) : 0;
    cursor = Math.min(cursor, picks.length - 1);
    const mark = (name) =>
        (picks[cursor] === name ? " at" : "") + (!typed && host() === name ? " now" : ""),
      open = (name, inner) =>
        `<button class="kmGo${mark(name)}" data-host="${safe(name)}" title="连接 ${safe(name)}">${inner}</button>`,
      facts = (m) =>
        [
          m.cards && `${m.cards} × ${safe(String(m.card || "GPU").replace(/^AMD |Radeon (AI )?(PRO )?/gi, ""))}`,
          m.memory && Math.round(m.memory / GiB) + " GB",
          safe(m.user),
          m.password && "<em>重启后要输密码</em>",
        ].filter(Boolean);
    const row = (m) =>
      dropping === m.host
        ? `<div class="kmAsk"><span>移除 ${safe(m.host)}？${m.key ? "<small>它上面 VAP 的公钥也会删掉</small>" : ""}</span><button data-yes>移除</button><button data-no>取消</button></div>`
        : `<div class="km">${open(m.host, `<i>${icon("chip")}</i><b>${safe(m.host)}</b><span>${facts(m).join(" · ") || "还没有读到显卡"}</span>${m.last ? `<time>${ago(m.last)}</time>` : ""}`)}<button class="kmDrop" data-drop="${safe(m.host)}" title="移除" aria-label="移除 ${safe(m.host)}">×</button></div>`;
    const plain = (list) =>
        `<div class="kmHosts plain">${list.map((n) => open(n, `<b>${safe(n)}</b>`)).join("")}</div>`,
      title = (text, n) => `<h3>${text}<span>${n}</span></h3>`;
    return (
      (used.length ? title("连接过", used.length) + `<div class="kmHosts">${used.map(row).join("")}</div>` : "") +
      (others.length ? title("SSH 配置", others.length) + plain(others) : "") +
      (fresh ? "<h3>新机器</h3>" + plain([typed]) : "")
    );
  }
  function renderIdle() {
    const html = machineRows(),
      typing = switchingHead(),
      form = !!signing && !probing && !typing,
      name = host();
    if (ready()) $("host").setAttribute("list", "headOptions");
    else $("host").removeAttribute("list");
    let head = "选一台机器",
      text = hostError || "从列表里选，或者输入新的机器名。",
      bad = !!hostError,
      action = "";
    if (typing) {
      bad = !picks.length;
      head = picks[cursor] || "机器名无效";
      text = bad ? "请输入主机名、域名或 SSH 别名。" : "按 Enter 连接" + (picks.length > 1 ? "，↑ ↓ 换一台。" : "。");
    } else if (probing) {
      head = (signing ? "正在登录 " : "正在连接 ") + name;
      text = "读取显卡、内存和磁盘信息。";
      bad = false;
      action = "取消";
    } else if (form && signing.trust) {
      head = "第一次连接 " + name;
      text = "请核对主机指纹，确认连到的就是这台机器。";
      bad = false;
    } else if (form) {
      head = "登录 " + name;
      text = hostError || signing.message || "这台机器没有免密登录。";
      bad = !!(hostError || signing.message);
    } else if (name) {
      head = hostError ? name + " 没连上" : name;
      text = hostError || "还没有连接。";
      action = hostError ? "重试" : "连接";
    }
    $("idleHead").textContent = head;
    $("idleText").textContent = text;
    $("idleText").className = bad ? "bad" : "";
    $("idleGo").hidden = !action;
    $("idleGo").textContent = action;
    $("idleGo").className = probing ? "" : "primary";
    $("signIn").hidden = !form;
    if (form) {
      $("siTrust").hidden = !signing.trust;
      $("siTrust").textContent = signing.trust || "";
      $("siFields").hidden = !!signing.trust;
      $("siGo").textContent = signing.trust ? "一致，继续" : "登录";
    }
    if ($("knownMachines").fingerprint === html) return;
    $("knownMachines").fingerprint = html;
    $("knownMachines").innerHTML = html;
  }
  function stopConnecting() {
    forget();
    signing = null;
    draw(false);
  }
  function choose(name) {
    const user = $("host").value.match(/^\s*[^@]+@/)?.[0].trim() || "";
    if (probing) stopConnecting();
    $("host").value = user + name;
    draw(false);
    return $("connect").onclick();
  }
  $("idleGo").onclick = () => (probing ? stopConnecting() : choose(host()));
  $("knownMachines").onclick = async (e) => {
    const data = e.target.closest("button")?.dataset;
    if (!data) return;
    if (data.host) return choose(data.host);
    const gone = "yes" in data && dropping;
    dropping = data.drop || "";
    renderIdle();
    if (!gone) return;
    try {
      const reply = await api("/api/machine/forget", { host: gone });
      known = reply.known;
      if (reply.message) flash(reply.message);
      if (remembered() === gone) localStorage.removeItem(machineKey);
    } catch (error) {
      flash(error.message);
    }
    renderIdle();
  };
  async function connect(retry = false, signedIn = false) {
    if (switchingHead()) return;
    if (probing || running) return;
    signing = null;
    const prior = ready(),
      old = available(),
      known = retry ? deviceSnapshot.slice() : [];
    forget();
    if (
      !host() ||
      nodes().some((x) => !x) ||
      new Set(nodes()).size !== nodes().length ||
      (cfg.distributed_cfg?.enable && nodes().length === 1)
    )
      hostError = host()
        ? "请填写主机与不重复的 Worker"
        : "请先选择运行实验的 Linux 机器";
    if (hostError) {
      draw();
      return;
    }
    const token = gpuToken,
      ns = nodes();
    deviceSnapshot = ns.map((_, i) =>
      known[i]?.gpus ? known[i] : { pending: true },
    );
    probing = true;
    draw();
    try {
      let next = 0;
      await Promise.all(
        Array.from({ length: Math.min(6, ns.length) }, async () => {
          while (next < ns.length && gpuToken === token) {
            const i = next++;
            if (deviceSnapshot[i]?.pending) await probeNode(ns[i], i, token);
          }
        }),
      );
      if (token !== gpuToken) return;
      verify(deviceSnapshot);
      cards = mergeCards(deviceSnapshot);
      conn = target();
      stamp = Date.now();
      remember();
      if (nodes().length === 1 && cards.length)
        knownRow(host(), { cards: cards.length, card: cards[0].name || cards[0].gfx, memory: cards[0].total, last: stamp / 1000 });
      const free = available(),
        c = clone(cfg),
        chosen = c.container_cfg.devices || [];
      let selection = chosen.filter((p) => free.includes(p));
      if (!prior && !chosen.length)
        selection = free.slice(0, Math.max(1, count(c)));
      if (prior && chosen.some((p) => old.includes(p) && !free.includes(p)))
        flash("设备状态已变化，请核对选卡");
      if (selection.length !== chosen.length && !first && !prior)
        flash("已按空闲设备更新选卡，请核对路径");
      first = false;
      probing = false;
      c.container_cfg.devices = selection;
      if (str(c) !== str(cfg)) commit(c);
      else draw();
      if (root().trim()) scan();
    } catch (e) {
      if (token === gpuToken) {
        probing = false;
        conn = "";
        if (deviceSnapshot[0]?.sign_in && !signedIn && nodes().length === 1) return signIn();
        hostError = deviceSnapshot.length === 1 ? deviceSnapshot[0].error || e.message : e.message;
        draw();
      }
    }
  }

  // The last machine the user connected to, also for a new browser tab.
  const machineKey = "vap.machine.v1";
  function remember() {
    try {
      localStorage.setItem(machineKey, host());
    } catch {}
  }
  function remembered() {
    try {
      return localStorage.getItem(machineKey) || "";
    } catch {
      return "";
    }
  }
  // Newer device states without leaving the connected page.
  async function renew() {
    const token = gpuToken;
    try {
      const rows = await request("gpu");
      if (token !== gpuToken || !ready()) return;
      verify(rows);
      deviceSnapshot = rows;
      cards = mergeCards(rows);
      stamp = Date.now();
      draw();
    } catch (e) {
      if (token === gpuToken)
        flash("刷新设备状态失败，显示的是上次检测的结果 · " + e.message);
    }
  }

  function acceptModels(res) {
    modelSnapshot = res;
    verify(res);
    const other = res.slice(1).map((r) => new Set(r.models.map((m) => m.name)));
    models = res[0].models.map((m) => ({
      ...m,
      missing: other.some((s) => !s.has(m.name)),
    }));
    skipped = res.reduce((n, r) => n + (r.skipped || 0), 0);
    listKey = identity();
  }
  async function scan() {
    if (switchingHead() || !ready()) return;
    forgetModels();
    const token = modelToken;
    if (!root().trim().startsWith("/")) {
      scanError = "请输入远端绝对路径";
      draw();
      return;
    }
    scanning = true;
    draw();
    try {
      const groups = new Map();
      for (const h of nodes()) {
        const dir = perHost[h]?.root || root().trim();
        if (!groups.has(dir)) groups.set(dir, []);
        groups.get(dir).push(h);
      }
      const byHost = new Map();
      await Promise.all(
        [...groups].map(async ([dir, hosts]) => {
          const responses = await request("models", hosts, dir);
          hosts.forEach((h, i) => byHost.set(h, responses[i]));
        }),
      );
      if (token !== modelToken) return;
      const res = nodes().map((h) => byHost.get(h));
      acceptModels(res);
    } catch (e) {
      if (token === modelToken) scanError = e.message;
    }
    if (token === modelToken) {
      scanning = false;
      draw();
    }
  }
  function constraints(c) {
    const g = c.container_cfg.devices || [],
      tp = val("tp", c),
      pp = val("pp", c),
      dp = val("dp", c),
      m = current(c),
      errors = [];
    if (g.some((d) => !available().includes(d)))
      errors.push("已选设备含占用或不可用的卡，请重新选卡");
    if (g.length && Math.floor(g.length / tp) * nodes(c).length < pp * dp)
      errors.push("每个 TP 组需在单个节点内放得下");
    if (m?.heads && m.heads % tp)
      errors.push("TP 需整除 " + m.heads + " 个注意力头");
    if (m?.layers && pp > m.layers) errors.push("PP 超过模型层数");
    if (val("ep", c) && tp * dp === 1) errors.push("EP 需要 TP × DP 大于 1");
    return errors;
  }
  function fits(tp, pp, dp, g, m) {
    return (
      tp >= 1 &&
      pp >= 1 &&
      dp >= 1 &&
      Math.floor(g / tp) * nodes().length >= pp * dp &&
      (!m?.heads || m.heads % tp === 0) &&
      (!m?.layers || pp <= m.layers)
    );
  }
  function options(k, total, m) {
    const [a, b, c] = ["tp", "pp", "dp"].map((x) => val(x));
    const out = [];
    for (let i = 1; i <= (k === "tp" ? total : total * nodes().length); i++) {
      const t = k === "tp" ? i : a,
        p = k === "pp" ? i : b,
        d = k === "dp" ? i : c;
      if (fits(t, p, d, total, m) && (!val("ep") || t * d > 1)) out.push(i);
    }
    return out;
  }
  function setRoot(c, path) {
    const previous = root(c);
    c.model_cfg.model_path = path;
    const mount = c.container_cfg.mounts?.find(
      (x) => x.source === previous && x.target === previous,
    );
    if (mount && previous) {
      mount.source = path;
      mount.target = path;
    }
  }
  // Slots only exist in the renderer. No placeholder goes to SSH or the run config.
  function graphNodes() {
    const actual = nodes();
    return cfg.distributed_cfg?.enable && actual.length === 1
      ? [host(), null, null]
      : actual;
  }
  // Multi-node plans remain readable by the CLI, but cannot be armed from this page.
  $("manyHosts").disabled = true;
  function addServer() {
    if (probing || running) return;
    modal(
      "添加工作节点",
      "<p>从 " +
        safe(live.head) +
        ' 通过 SSH 访问节点。可输入多台主机，每行一个主机名、IP 或 SSH 别名。</p><textarea id="workerInput" aria-label="工作节点地址" placeholder="worker-01&#10;worker-02" spellcheck="false"></textarea><small>添加后在拓扑中点击「预连接集群」检测设备与权重。</small>',
      () => {
        const added = $("workerInput")
          .value.trim()
          .split(/[\s,，]+/);
        if (!added.every((h) => /^[a-z0-9_][a-z0-9_.-]{0,252}$/i.test(h)))
          throw Error("请填写有效的工作节点地址");
        const all = [...nodes(), ...added];
        if (new Set(all.map((h) => h.toLowerCase())).size !== all.length)
          throw Error("节点不能重复，也不能与主节点相同");
        if (all.length > 32) throw Error("最多支持 32 台节点");
        const next = clone(cfg);
        next.distributed_cfg.worker_nodes = all.slice(1);
        commit(next);
      },
      "添加到拓扑",
    );
    $("workerInput").focus();
  }
  $("addServer").onclick = addServer;
  let locked = false;
  function syncHead() {
    const pending = switchingHead(),
      empty = !host();
    $("mode").textContent = host() || "未连接机器";
    $("headChange").hidden = !pending || empty;
    $("parameterTab").disabled = $("planTab").disabled = (pending && !ready()) || empty;
    if (empty || locked)
      for (const id of ["nodes", "advanced", "export"])
        $(id).disabled = empty;
    locked = empty;
    if (!pending) return;
    const valid = /^[a-z0-9_][a-z0-9_.-]{0,252}$/.test(destination());
    $("oneHost").disabled = $("manyHosts").disabled = true;
    $("prepare").disabled = $("scan").disabled = $("speed").disabled = true;
    $("connect").disabled = !valid || running || posting;
    $("connect").textContent = "预连接并检测";
    $("connect").title = "通过 SSH 只读检测这台机器";
    $("connect").classList.add("primary");
    if (ready()) {
      $("hostInfo").textContent = "现在仍连着 " + host() + "，下面显示的还是它。点「预连接并检测」才会换成 " + destination() + "。";
      return;
    }
    $("idle").hidden = false;
    $("connState").textContent = "待连接";
    $("connState").title = host();
    renderIdle();
  }
  function cancelHead() {
    $("host").value = host();
    draw(false);
  }
  $("cancelHead").onclick = cancelHead;
  $("host").oninput = () => {
    cursor = -1;
    if (switchingHead()) syncHead();
    else draw(false);
  };
  $("host").onfocus = () => $("host").select();
  $("host").onblur = () => {
    if (!destination()) $("host").value = host();
  };
  $("host").onkeydown = (e) => {
    if (e.isComposing) return;
    if (e.key === "Escape") cancelHead();
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (step && !ready() && switchingHead() && picks.length) {
      e.preventDefault();
      cursor = (cursor + step + picks.length) % picks.length;
      renderIdle();
      $("knownMachines").querySelector(".at")?.scrollIntoView({ block: "nearest" });
    }
    if (e.key !== "Enter") return;
    if (!ready() && switchingHead() && picks[cursor]) choose(picks[cursor]);
    else $("connect").onclick();
  };
  $("connect").onclick = () => {
    if ($("connect").disabled) return;
    const user = $("host").value.includes("@") ? $("host").value.trim().split("@")[0] : "";
    if (switchingHead()) {
      const next = clone(cfg);
      next.host = destination();
      next.container_cfg.devices = [];
      commit(next, { poolReset: true });
    }
    $("host").value = host();
    return user ? signIn({ user }) : connect();
  };
  $("editModel").onclick = () => chooseTab("parameter", true);
  $("root").oninput = () => {
    const c = clone(cfg);
    setRoot(c, $("root").value);
    commit(c, { update: false });
  };
  $("root").onchange = () => {
    const c = clone(cfg);
    setRoot(c, $("root").value.trim());
    commit(c);
    if (ready() && root() && !scanning && !listed()) scan();
  };
  $("root").onkeydown = (e) => {
    if (e.key === "Enter" && !e.isComposing) {
      $("root").blur();
      if (!scanning) scan();
    }
  };
  $("scan").onclick = () => {
    if (!scanning) scan();
  };
  $("filter").oninput = () => draw(false);
  $("model").onchange = () => {
    $("filter").value = "";
    change("model", $("model").value);
  };
  function selectCards(paths) {
    const c = clone(cfg);
    c.container_cfg.devices = paths;
    commit(c);
  }
  $("gpus").onclick = (e) => {
    const b = e.target.closest("[data-index]");
    if (!b || b.disabled) return;
    const path = cards[+b.dataset.index].path,
      g = cfg.container_cfg.devices || [];
    selectCards(
      g.includes(path)
        ? g.filter((p) => p !== path)
        : available().filter((p) => g.includes(p) || p === path),
    );
  };
  $("allFree").onclick = () => selectCards(available());
  const required = () =>
    Math.ceil((val("pp") * val("dp")) / nodes().length) * val("tp");
  $("match").onclick = () => selectCards(available().slice(0, required()));
  $("fit").onclick = () => {
    let c = clone(cfg),
      g = c.container_cfg.devices?.filter((d) => available().includes(d)) || [];
    if (!g.length) g = available();
    c.container_cfg.devices = g;
    let t = g.length;
    while (t > 1 && !fits(t, 1, 1, g.length, current())) t--;
    put(c, "tp", t);
    put(c, "pp", 1);
    put(c, "dp", 1);
    if (t === 1) put(c, "ep", false);
    commit(c);
  };
  function mem(g) {
    return g?.used == null || !g.total
      ? "显存未知"
      : (g.used / GiB).toFixed(1) + " / " + Math.round(g.total / GiB) + " GiB";
  }
  function renderCards(selected) {
    const fingerprint = str([nodes(), cards, selected]);
    if ($("gpus").fingerprint === fingerprint) return;
    const focused = document.activeElement?.dataset.index;
    const previously = new Set(
      [...$("gpus").querySelectorAll("[aria-pressed=true]")].map(
        (el) => el.dataset.index,
      ),
    );
    $("gpus").fingerprint = fingerprint;
    $("gpus").innerHTML = cards
      .map((g, i) => {
        const enabled = g.state === "空闲",
          on = selected.includes(g.path);
        const title = g.data
          .map(
            (t, j) =>
              nodes()[j] +
              " · " +
              g.path +
              " · " +
              (t
                ? mem(t) + (t.util == null ? "" : " · 利用率 " + t.util + "%")
                : "未检测到"),
          )
          .join("\n");
        const pct =
          g.total && g.used != null
            ? Math.min(100, (100 * g.used) / g.total)
            : 0;
        return (
          '<button class="gpu" data-index="' +
          i +
          '" data-node="' +
          safe(g.path.split("/").pop()) +
          '" aria-pressed="' +
          on +
          '" ' +
          (enabled ? "" : "disabled") +
          ' title="' +
          safe(title) +
          '"><span class="glabel"><b>' +
          icon("chip") +
          "GPU " +
          String(i).padStart(2, "0") +
          "</b>" +
          icon(on ? "ok" : "off") +
          "</span><small>" +
          mem(g) +
          '</small><span class="meter"><i style="width:' +
          pct +
          '%"></i></span><span class="glabel"><small>' +
          safe(g.path.split("/").pop()) +
          "</small><em>" +
          g.state +
          "</em></span></button>"
        );
      })
      .join("");
    for (const el of $("gpus").querySelectorAll("[aria-pressed=true]"))
      if (!previously.has(el.dataset.index)) el.classList.add("onNow");
    if (focused != null)
      $("gpus").children[+focused]?.focus({ preventScroll: true });
  }
  // Scans replace the models array. Reuse its option nodes until the scan,
  // directory, filter or loading state changes.
  let modelMenu;
  function renderDiscovery(check, update) {
    const ok = ready(),
      free = available(),
      g = cfg.container_cfg.devices || [],
      selected = g.filter((x) => free.includes(x)),
      m = current(),
      multi = nodes().length > 1;
    if (update) $("root").value = root();
    $("weightCount").textContent = scanning
      ? "正在扫描权重目录…"
      : listed()
        ? "模型权重 · " + models.length + " 个候选目录"
        : "模型权重";
    $("currentModel").textContent =
      scanError || m?.name || val("model") || "请在实验参数中选择权重";
    $("currentModel").title = $("currentModel").textContent;
    $("nodes").innerHTML =
      (cfg.distributed_cfg?.enable ? "管理节点" : "SSH 与 Ray 设置") +
      " " +
      icon("right");
    $("connect").title = "只读检测当前 Linux 主机的设备与权重目录";
    $("hostInfo").textContent = "";
    $("connect").disabled = probing;
    $("connect").textContent = probing
      ? "正在连接…"
      : ok
        ? "刷新设备"
        : "预连接并检测";
    $("connect").insertAdjacentHTML(
      "afterbegin",
      icon(ok || probing ? "rotate" : "connect"),
    );
    $("connect").classList.toggle("primary", !ok);
    const detected = new Date(stamp);
    const when = detected.toLocaleTimeString("zh-CN", { hour12: false });
    $("connState").title = ok
      ? "上次检测 " + detected.toLocaleString("zh-CN") + " · 启动前重新校验"
      : "";
    $("connState").textContent = ok
      ? "已检测 " + when
      : probing
        ? "检测中"
        : "未连接";
    $("connState").className = "ml " + (ok ? "mint" : "");
    document.body.classList.toggle("found", ok);
    document.body.classList.toggle("busy", probing);
    $("idle").hidden = ok;
    $("inventory").hidden = !ok;
    renderIdle();
    if (ok) {
      renderCards(selected);
      serverView.update(multi ? "" : host(), deviceSnapshot[0]?.host, cards, selected);
      machineTestView.update(
        multi ? "" : host(),
        selected,
        cfg.model_cfg.model_name && root().startsWith("/")
          ? root().replace(/\/+$/, "") + "/" + cfg.model_cfg.model_name
          : null,
      );
      $("gpuCaption").innerHTML =
        (multi ? "每节点 " : "") +
        "<strong>" +
        cards.length +
        " GPU</strong><span>" +
        free.length +
        " 空闲</span><span>" +
        selected.length +
        " 已选</span>";
      $("match").hidden = false;
      $("match").disabled = !free.length || required() > free.length;
      $("allFree").disabled = !free.length;
      $("wire").textContent = free.length
        ? multi
          ? "仅可选所有节点共同空闲的路径 · 显示最高占用"
          : "点卡片选中或取消　·　显存已用超过 1 GiB 标为占用"
        : "没有共同空闲的设备，请刷新或切换主机";
      $("wire").className = free.length ? "" : "warn";
    }
    $("scan").disabled = !ok || scanning;
    $("scan").innerHTML = icon("search") + (scanning ? "扫描中…" : "扫描目录");
    const selectable = models.filter((x) => !x.missing);
    $("filter").hidden = models.length < 8;
    const term = $("filter").value.trim().toLowerCase();
    const menuKey = str([
      ok,
      scanning,
      listed(),
      root(),
      term,
      term ? m?.name : null,
    ]);
    if (modelMenu?.models !== models || modelMenu.key !== menuKey) {
      const shown = models.filter(
        (x) => x.name.toLowerCase().includes(term) || x.name === m?.name,
      );
      $("model").disabled = !listed() || !selectable.length;
      $("model").innerHTML =
        '<option value="" disabled>' +
        (!ok
          ? "请先连接主机"
          : scanning
            ? "正在读取…"
            : !listed()
              ? "等待扫描"
              : selectable.length
                ? "选择权重目录"
                : "未发现可用权重") +
        "</option>" +
        shown
          .map(
            (x) =>
              '<option value="' +
              safe(x.name) +
              '" ' +
              (x.missing ? "disabled" : "") +
              ">" +
              safe(x.name === "." ? root() : x.name) +
              (x.missing ? " · Worker 缺失" : "") +
              "</option>",
          )
          .join("");
      modelMenu = { models, key: menuKey, shownCount: shown.length };
    }
    const selection = m?.name || "";
    if ($("model").value !== selection) $("model").value = selection;
    $("model").title = m ? m.name : "";
    $("modelInfo").textContent =
      scanError ||
      (scanning
        ? "正在读取各节点目录…"
        : listed()
          ? (term ? modelMenu.shownCount + " / " : "") +
            models.length +
            " 个候选目录" +
            (multi ? " · " + selectable.length + " 个各节点共有" : "") +
            (skipped ? " · 跳过 " + skipped + " 个无权限目录" : "") +
            (m
              ? (m.heads
                  ? "　/　" + m.heads + " 个注意力头"
                  : "　/　未读取到注意力头数") +
                (m.layers ? "　/　" + m.layers + " 层" : "")
              : selectable.length
                ? "　请选择要使用的权重"
                : "　请核对路径与权限")
          : "");
    $("modelInfo").className = scanError || (listed() && !m) ? "bad" : "";
    for (let k of ["tp", "pp", "dp"]) {
      let opts = ok ? options(k, selected.length, m) : [],
        v = val(k);
      $(k).innerHTML =
        (!opts.includes(v)
          ? '<option disabled value="' +
            safe(v) +
            '">' +
            (ok ? safe(v) + " · 待调整" : "—") +
            "</option>"
          : "") + opts.map((x) => "<option>" + x + "</option>").join("");
      $(k).value = v;
      $(k).disabled = !opts.length;
    }
    $("ep").disabled =
      !ok || !selected.length || (!val("ep") && val("tp") * val("dp") === 1);
    const wrong =
      ok &&
      (!fits(val("tp"), val("pp"), val("dp"), selected.length, m) ||
        selected.length !== g.length ||
        (val("ep") && val("tp") * val("dp") === 1));
    $("world").classList.toggle("bad", wrong);
    if (!ok) $("world").textContent = "等待设备";
    $("fit").hidden = !wrong || !free.length;
    $("policy").textContent = !ok
      ? "连接后按选卡数量生成可选值"
      : wrong
        ? "当前组合不可用"
        : m?.heads
          ? "已检查卡数和注意力头整除条件"
          : "仅按设备容量筛选，模型兼容性待核对";
    $("modelInfo").title = m ? m.name : "";
    devicesBlocked = !ok || !m || !selected.length || wrong;
    updateActions(check, !!m);
    $("export").title = ok
      ? "导出当前 VAP 配置"
      : "尚未探测主机，将导出未验证的配置";
    if (!ok)
      tell(host() ? "检测设备后才能启动" : "先选择并连接一台机器");
    else if (!m) tell(scanning ? "正在读取权重目录…" : "还没有选择模型权重", "tip");
    renderCluster();
  }
  $("help").onclick = () =>
    modal(
      "设备与权重发现",
      "<p>实验在 " +
        safe(live.head) +
        " 上启动。多机模式下，点击预连接后才通过 SSH 检测工作节点。手动测速会在每对节点间双向传输数据。</p><p>显存占用超过 1 GiB 视为忙碌。多机模式按所有节点共同空闲的设备路径选卡。</p><p>权重搜索范围由服务配置和 VAP_MODEL_ROOTS 指定。当前目录：" +
        safe(roots.join("、")) +
        "。检测到元数据后，按注意力头数与层数筛选并行选项。</p><p>校验通过后，点击确认启动才会提交实验。Agent 可以替你改配置，启动前会先问你。</p>",
      null,
    );

  const sections = [
    "模型与镜像",
    "多机与 Ray",
    "时钟探针",
    "容器资源",
    "vLLM 部署",
    "压测参数",
    "Profiler",
  ];
  function parameterEditor(page = 0) {
    let draft = clone(cfg),
      active = page;
    draft.distributed_cfg ??= clone(initial.distributed_cfg);
    draft.clock_probe_cfg ??= clone(initial.clock_probe_cfg);
    const d = draft.distributed_cfg,
      k = draft.clock_probe_cfg,
      c = draft.container_cfg;
    const kvSections = ["vllm_deploy_cfg", "vllm_bench_cfg", "profiler_cfg"];
    const attr = (v) => safe(v ?? "");
    const text = (label, id, value, type = "text", extra = "") =>
      "<label>" +
      label +
      '<input id="p_' +
      id +
      '" type="' +
      type +
      '" value="' +
      attr(value) +
      '" ' +
      extra +
      "></label>";
    const box = (label, id, checked) =>
      '<label class="checkBox"><input id="p_' +
      id +
      '" type="checkbox" ' +
      (checked ? "checked" : "") +
      ">" +
      label +
      "</label>";
    const fields = (...els) =>
      '<div class="fields two">' + els.join("") + "</div>";
    const value = (id) => $("p_" + id).value.trim(),
      checked = (id) => $("p_" + id).checked;
    function numeric(id, max = 65535) {
      let n = Number(value(id));
      if (
        !Number.isFinite(n) ||
        n <= 0 ||
        n > max ||
        (max === 65535 && !Number.isInteger(n))
      )
        throw Error("请检查端口与时间间隔");
      return n;
    }
    const list = (id, label) =>
      '<div class="subline">' +
      label +
      '<button class="mini ml" id="add_' +
      id +
      '">＋ 添加</button></div><div id="rows_' +
      id +
      '"></div>';
    const rowData = (id) =>
      [...$("rows_" + id).children].map((row) =>
        [...row.querySelectorAll("input,select")].map((n) => n.value),
      );
    function row(id, values, placeholders) {
      const el = document.createElement("div");
      el.className = "editRow " + id;
      el.innerHTML =
        values
          .map(
            (v, i) =>
              '<input aria-label="' +
              attr(placeholders[i]) +
              '" placeholder="' +
              attr(placeholders[i]) +
              '" value="' +
              attr(v) +
              '" ' +
              (id === "workers" ? 'list="hosts"' : "") +
              ">",
          )
          .join("") +
        '<button class="bare" title="删除此项">' +
        icon("close") +
        "</button>";
      el.lastChild.onclick = () => el.remove();
      $("rows_" + id).append(el);
      return el;
    }
    function wire(id, rows, labels) {
      for (const v of rows) row(id, v, labels);
      $("add_" + id).onclick = () =>
        row(
          id,
          labels.map(() => ""),
          labels,
        ).firstChild.focus();
    }
    function pairMap(id) {
      let obj = Object.create(null);
      for (let [key, v, type] of rowData(id)) {
        key = key.trim();
        if (!key && !v) continue;
        if (!key || Object.hasOwn(obj, key))
          throw Error("参数名不能为空或重复 · " + key);
        if (type === "开关") v = null;
        if (type === "数字") {
          if (!v.trim() || !Number.isFinite(+v))
            throw Error("请输入有效数字 · " + key);
          v = +v;
        }
        if (type === "布尔") {
          if (!["true", "false"].includes(v.trim()))
            throw Error("布尔值需要 true 或 false · " + key);
          v = v.trim() === "true";
        }
        if (type === "JSON") v = JSON.parse(v);
        obj[key] = v;
      }
      return obj;
    }
    function kvRow(key = "", v = "") {
      const tp =
        v === null
          ? "开关"
          : typeof v === "object"
            ? "JSON"
            : typeof v === "number"
              ? "数字"
              : typeof v === "boolean"
                ? "布尔"
                : "文本";
      const el = row(
        "params",
        [key, v === null ? "" : tp === "JSON" ? JSON.stringify(v) : String(v)],
        ["参数名", "参数值"],
      );
      const choice = document.createElement("select");
      choice.setAttribute("aria-label", "值类型");
      choice.innerHTML = ["文本", "数字", "开关", "布尔", "JSON"]
        .map((t) => "<option>" + t + "</option>")
        .join("");
      el.insertBefore(choice, el.lastChild);
      choice.value = tp;
      const input = el.children[1];
      choice.onchange = () => {
        input.disabled = choice.value === "开关";
        if (input.disabled) input.value = "";
        input.placeholder = input.disabled
          ? "无参数值"
          : choice.value === "布尔"
            ? "true / false"
            : "参数值";
      };
      choice.onchange();
      return el;
    }
    function storeTab() {
      if (active === 0) {
        draft.model_cfg.model_name = value("model");
        setRoot(draft, value("root"));
        draft.run_name = value("name");
        c.image_name = value("image");
        c.image_tag = value("tag");
      } else if (active === 1) {
        d.enable = checked("enable");
        d.ray_port = numeric("ray");
        d.sshkey_path = value("key") || null;
        d.worker_nodes = rowData("workers")
          .map(([s]) => s.trim())
          .filter(Boolean);
        if (!d.enable) k.enabled = false;
      } else if (active === 2) {
        k.enabled = checked("clock") && d.enable;
        k.mode = value("mode");
        k.apply_clc_on_warning = checked("clc");
        k.port = numeric("port");
        k.interval_ms = numeric("int", Infinity);
        k.hardware_interval_ms = numeric("hw", Infinity);
        k.hardware_interface = value("nic") || null;
        k.hardware_phc_device = value("phc") || null;
      } else if (active === 3) {
        c.devices = rowData("paths")
          .map(([v]) => v.trim())
          .filter(Boolean);
        c.mounts = rowData("mounts")
          .filter((r) => r.some(Boolean))
          .map(([source, target, type]) => {
            if (!source.trim() || !target.trim())
              throw Error("请填写挂载源和目标");
            return {
              source: source.trim(),
              target: target.trim(),
              type: type.trim() || "bind",
            };
          });
        c.env_vars = pairMap("env");
      } else {
        const name = kvSections[active - 4],
          next = pairMap("params");
        if (active !== 6) {
          const counterpart = draft[kvSections[active === 4 ? 1 : 0]];
          for (const field of ["--host", "--port"]) {
            if (Object.hasOwn(next, field)) counterpart[field] = next[field];
            else delete counterpart[field];
          }
        }
        draft[name] = next;
      }
    }
    function paint() {
      $("drawerTitle").textContent = "全部参数";
      $("drawerBody").innerHTML =
        '<div class="editShell"><div id="paramNav">' +
        sections
          .map(
            (x, i) =>
              '<button class="bare ' +
              (active === i ? "chosen" : "") +
              '" data-page="' +
              i +
              '">' +
              x +
              "</button>",
          )
          .join("") +
        '<button class="bare" id="raw">完整 JSON</button></div><div id="editPanel"></div></div>';
      let el = $("editPanel");
      function show(fn) {
        try {
          storeTab();
          $("error").textContent = "";
          fn();
        } catch (e) {
          $("error").textContent = e.message;
        }
      }
      $("paramNav").onclick = (e) => {
        if (e.target.dataset.page != null)
          show(() => {
            active = Number(e.target.dataset.page);
            paint();
          });
      };
      $("raw").onclick = () =>
        show(() => {
          $("drawer").close();
          jsonModal(
            "完整 JSON",
            "编辑全部字段，应用后会同步到启动页。",
            draft,
            (v) => commit(v, { poolReset: true }),
          );
        });
      if (active === 0) {
        el.innerHTML =
          text("模型 ID · 相对目录", "model", draft.model_cfg.model_name) +
          text("权重根目录", "root", root(draft)) +
          text("实验名称模板", "name", draft.run_name) +
          text("Docker 镜像", "image", c.image_name) +
          text("镜像标签", "tag", c.image_tag);
      } else if (active === 1) {
        el.innerHTML =
          box("启用多机运行", "enable", d.enable) +
          fields(
            text("Ray Head 端口", "ray", d.ray_port, "number"),
            text("VAP 的 SSH 密钥路径 · 可选", "key", d.sshkey_path),
          ) +
          list("workers", "Worker 节点") +
          "<p>预连接和运行均从 Linux 主节点访问 Worker。请填写主节点上的 SSH 别名或地址。</p>";
        wire(
          "workers",
          (d.worker_nodes || []).map((x) => [x]),
          ["Worker 主机名"],
        );
      } else if (active === 2) {
        el.innerHTML =
          (d.enable
            ? ""
            : "<p>时钟探针适用于多机实验，请先在「多机与 Ray」启用。</p>") +
          box("启用时钟探针", "clock", k.enabled) +
          fields(
            '<label>探测方式<select id="p_mode"><option>hardware</option><option>software</option><option>auto</option></select></label>',
            text("端口", "port", k.port, "number"),
            text("软件间隔 · ms", "int", k.interval_ms, "number"),
            text("硬件间隔 · ms", "hw", k.hardware_interval_ms, "number"),
            text("首选网卡", "nic", k.hardware_interface),
            text("PHC 设备", "phc", k.hardware_phc_device),
          ) +
          box("对齐检查告警时应用 CLC", "clc", k.apply_clc_on_warning);
        $("p_mode").value = k.mode;
        $("p_clock").disabled = !d.enable;
      } else if (active === 3) {
        el.innerHTML =
          list("paths", "设备路径") +
          list("mounts", "挂载 · 主机路径 / 容器路径 / 类型") +
          list("env", "环境变量");
        wire(
          "paths",
          (c.devices || []).map((x) => [x]),
          ["/dev/dri/renderD…"],
        );
        wire(
          "mounts",
          (c.mounts || []).map((x) => [x.source, x.target, x.type || "bind"]),
          ["主机路径", "容器路径", "bind"],
        );
        wire("env", Object.entries(c.env_vars || {}), ["变量名", "值"]);
      } else {
        el.innerHTML =
          "<p>" +
          (active === 6
            ? "修改采集参数。布尔值请填 true 或 false。"
            : "部署与压测的 --host 和 --port 同步更新。无值参数请选择「开关」。") +
          "</p>" +
          list("params", sections[active] + " · 参数名 / 值 / 类型");
        for (const [key, v] of Object.entries(draft[kvSections[active - 4]]))
          kvRow(key, v);
        $("add_params").onclick = () => kvRow().firstChild.focus();
      }
    }
    modal("全部参数", "", () => {
      storeTab();
      commit(draft, { poolReset: true });
    });
    $("drawer").classList.add("expanded");
    paint();
  }
  for (const [button, page] of Object.entries({
    advanced: 0,
    env: 0,
    nodes: 1,
    weightOpts: 3,
    deploy: 4,
    benchOpts: 5,
  }))
    $(button).onclick = () => parameterEditor(page);

  const narrowScreen = matchMedia("(max-width:840px)");
  const tabNames = ["machine", "parameter", "plan"];
  let workspace = "machine";
  function chooseTab(name, focus = false) {
    if (switchingHead() && name !== "machine") {
      if (!ready()) return;
      cancelHead();
    }
    if (name === "plan" && !narrowScreen.matches) name = "parameter";
    workspace = name;
    syncWorkspace();
    if (focus) $(name + "Tab").focus({ preventScroll: true });
    if (name === "machine") {
      aim();
      if (rates.length || running)
        $("dragNote").textContent =
          "双向吞吐 · Gb/s" + (stage.clientWidth >= 480 ? "　RTT · ms" : "");
    }
  }
  function syncWorkspace() {
    const mobile = narrowScreen.matches;
    const panel = $("planPanel");
    $("planTab").hidden = !mobile;
    if (mobile) {
      panel.setAttribute("role", "tabpanel");
      panel.setAttribute("aria-labelledby", "planTab");
    } else {
      panel.removeAttribute("role");
      panel.removeAttribute("aria-labelledby");
    }
    $("layout").dataset.tab = workspace;
    for (const name of tabNames) {
      const active = name === workspace;
      $(name + "Tab").setAttribute("aria-selected", String(active));
      $(name + "Tab").tabIndex = active ? 0 : -1;
      $(name + "Panel").hidden = !active && (name !== "plan" || mobile);
    }
  }
  for (const name of tabNames) {
    const el = $(name + "Tab");
    el.onclick = () => chooseTab(name);
    el.onkeydown = (e) => {
      const shown = tabNames.filter((n) => !$(n + "Tab").hidden),
        index = shown.indexOf(name);
      const end = shown.length - 1;
      const target = {
        ArrowLeft: index === 0 ? end : index - 1,
        ArrowRight: index === end ? 0 : index + 1,
        Home: 0,
        End: end,
      }[e.key];
      if (target != null) {
        e.preventDefault();
        chooseTab(shown[target], true);
      }
    };
  }
  narrowScreen.addEventListener("change", () => chooseTab(workspace));

  let deviceSnapshot = [],
    modelSnapshot = [],
    perHost = Object.create(null),
    chosenNode = "",
    graphKey = "",
    paneKey = "",
    motionOff = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const custom = () =>
    nodes().length > 1 &&
    nodes().some((h) => perHost[h] && Object.keys(perHost[h]).length);
  const pathsForModels = () =>
    str(nodes().map((h) => perHost[h]?.root || root()));
  const sharedNIC = () => cfg.container_cfg.env_vars?.NCCL_SOCKET_IFNAME || "";
  function project() {
    const overrides = Object.create(null);
    for (const h of nodes()) if (perHost[h]) overrides[h] = perHost[h];
    return {
      format: "vap-cluster-plan/1",
      head: host(),
      config: cfg,
      overrides,
    };
  }
  function savePlan() {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([str(project()) + "\n"], { type: "application/json" }),
    );
    a.download = (runName() || "vap") + ".cluster.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1800);
  }
  function validatePlan(v) {
    const special = v?.format === "vap-cluster-plan/1",
      c = special ? v.config : v;
    validShape(c);
    if (special) {
      if (
        v.head !== host(c) ||
        !v.head.trim() ||
        !v.overrides ||
        Array.isArray(v.overrides) ||
        typeof v.overrides !== "object"
      )
        throw Error("集群方案不完整");
      const all = [
        v.head,
        ...(c.distributed_cfg?.enable
          ? c.distributed_cfg.worker_nodes || []
          : []),
      ];
      if (
        new Set(all).size !== all.length ||
        !all.every((h) => typeof h === "string" && h.trim())
      )
        throw Error("检查节点名称");
      for (const [h, o] of Object.entries(v.overrides)) {
        if (
          !all.includes(h) ||
          !o ||
          typeof o !== "object" ||
          Array.isArray(o) ||
          Object.keys(o).some((k) => !["devices", "root", "nic"].includes(k))
        )
          throw Error("节点字段无效");
        if (
          (o.root != null &&
            (typeof o.root !== "string" || !o.root.startsWith("/"))) ||
          (o.nic != null && typeof o.nic !== "string") ||
          (o.devices != null &&
            (!Array.isArray(o.devices) ||
              !o.devices.every(
                (p) => typeof p === "string" && p.startsWith("/dev/"),
              ) ||
              new Set(o.devices).size !== o.devices.length))
        )
          throw Error("节点配置格式无效");
      }
    }
    return { special, c };
  }
  function loadPlan(v) {
    const { special, c } = validatePlan(v);
    chooseTab("machine");
    view = "map";
    chosenNode = "";
    forget();
    commit(c, {
      poolReset: true,
      plan: special ? v.overrides : {},
      head: special ? v.head : null,
    });
  }
  function modifyHost(h, fields) {
    const plan = Object.assign(Object.create(null), clone(perHost)),
      before = pathsForModels();
    const o = { ...(plan[h] || {}), ...fields };
    const defaults = {
      root: root(),
      nic: sharedNIC(),
      devices: cfg.container_cfg.devices || [],
    };
    for (const key of Object.keys(o))
      if (o[key] == null || str(o[key]) === str(defaults[key])) delete o[key];
    if (Object.keys(o).length) plan[h] = o;
    else delete plan[h];
    if (str(plan) === str(perHost)) {
      paneKey = "";
      renderCluster();
      return;
    }
    commit(clone(cfg), { plan });
    if (before !== pathsForModels()) {
      forgetModels();
      if (ready()) scan();
      else draw();
    }
  }
  const surface = $("space"),
    ink = surface.getContext("2d"),
    stage = $("net");
  let yaw = 0,
    tilt = 0.56,
    drag = null,
    hover = -1,
    viewTime = 0,
    lastDraw = 0,
    redraw = true,
    focusAt = -1,
    frame = 0;
  const TAU = 2 * Math.PI;
  const linkLabels = document.createElement("div");
  linkLabels.id = "linkLabels";
  stage.append(linkLabels);
  let selectedRate = -1,
    labelKey = "";
  const linkIndex = (a, b, n) => (a * (2 * n - a - 1)) / 2 + b - a - 1;
  function mountRates() {
    const ns = nodes(),
      w = stage.clientWidth,
      small = w < 480;
    const key = str([ns, rates, activeEdge, small]);
    if (key === labelKey) return;
    labelKey = key;
    linkLabels.replaceChildren();
    if (!rates.length && activeEdge === null) return;
    const arrow =
      '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 8h12m-5-5 5 5-5 5"/></svg>';
    const fmt = (v) => Number(v).toFixed(small ? 1 : 2);
    for (const [k, [a, b]] of pairs().entries()) {
      const r = rates[k];
      if (!r && k !== activeEdge) continue;
      const btn = document.createElement("button");
      btn.className =
        "linkRate" + (r?.error ? " lostRate" : !r ? " measuring" : "");
      btn.dataset.pair = k;
      const label = !r
        ? "测速中"
        : r.error
          ? "测速失败"
          : ns[a] +
            " → " +
            ns[b] +
            "  " +
            Number(r.forward).toFixed(2) +
            " Gb/s，" +
            ns[b] +
            " → " +
            ns[a] +
            "  " +
            Number(r.reverse).toFixed(2) +
            " Gb/s，RTT " +
            Number(r.rtt).toFixed(2) +
            " ms";
      btn.title = (r && !r.error ? "" : ns[a] + " ↔ " + ns[b] + " · ") + label;
      btn.setAttribute("aria-label", btn.title + " · 查看测速详情");
      btn.innerHTML =
        !r || r.error
          ? label
          : "<span>" +
            arrow +
            fmt(r.forward) +
            "</span><span>" +
            arrow +
            fmt(r.reverse) +
            "</span><small>" +
            Number(r.rtt).toFixed(2) +
            " ms</small>";
      btn.onclick = () => {
        if (dragged) return;
        selectedRate = k;
        showView("speed");
        $("throughput")
          .querySelector(".focusRate")
          ?.scrollIntoView({ block: "nearest" });
      };
      btn.hidden = true;
      linkLabels.append(btn);
    }
  }
  function pinRate(i, j, n, p1, p2) {
    const b = linkLabels.querySelector(
      '[data-pair="' + linkIndex(i, j, n) + '"]',
    );
    if (!b) return;
    const fraction = n === 3 && i === 0 ? 0.43 : 0.5;
    const [x, y] = plus(p1, p2, fraction);
    const deg = (Math.atan2(p2[1] - p1[1], p2[0] - p1[0]) * 180) / Math.PI;
    b.hidden = false;
    b.style.left = Math.round(x) + "px";
    b.style.top = Math.round(y) + "px";
    b.style.setProperty("--direction", deg + "deg");
  }
  function aim() {
    redraw = true;
    if (!frame) frame = requestAnimationFrame(paint);
  }
  function xyz(i, n) {
    if (n === 2) return [i ? 3.4 : -3.4, 0];
    if (n === 3)
      return [
        [0, -3.3],
        [-4.6, 2.12],
        [4.6, 2.12],
      ][i];
    if (n === 4)
      return [
        [-3.2, -3.3],
        [3.2, -3.3],
        [-3.2, 2.5],
        [3.2, 2.5],
      ][i];
    const cols = Math.ceil(Math.sqrt(n * 1.5)),
      rows = Math.ceil(n / cols);
    return [
      ((i % cols) - (cols - 1) * 0.5) * 5.4,
      (Math.floor(i / cols) - (rows - 1) * 0.5) * 5.6,
    ];
  }
  function stateOf(i) {
    const d = deviceSnapshot[i];
    if (d?.error) return "failed";
    if (d?.gpus) return "up";
    return d?.pending ? "seeking" : "waiting";
  }
  const lightOf = (i) =>
    ({
      failed: "#ff506a",
      up: "#52fed2",
      seeking: "#92bcff",
      waiting: "#8faff7",
    })[stateOf(i)];
  const plus = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  function path(points, closed = false) {
    ink.beginPath();
    points.forEach(([x, y], i) => (i ? ink.lineTo(x, y) : ink.moveTo(x, y)));
    if (closed) ink.closePath();
  }
  function poly(p, color, stroke, w = 0.6) {
    path(p, true);
    ink.fillStyle = color;
    ink.fill();
    if (stroke) {
      ink.lineWidth = w;
      ink.strokeStyle = stroke;
      ink.stroke();
    }
  }
  function line(p, c, w = 1) {
    path(p);
    ink.strokeStyle = c;
    ink.lineWidth = w;
    ink.stroke();
  }
  function dot([x, y], r, c, glow = 0) {
    if (glow) {
      ink.shadowColor = c;
      ink.shadowBlur = glow;
    }
    ink.beginPath();
    ink.arc(x, y, r, 0, TAU);
    ink.fillStyle = c;
    ink.fill();
    if (glow) ink.shadowBlur = 0;
  }
  function grad(p, a, b) {
    const fill = ink.createLinearGradient(...p[0], ...p[2]);
    fill.addColorStop(0, a);
    fill.addColorStop(1, b);
    return fill;
  }
  function paint(now) {
    frame = 0;
    if (stage.offsetWidth === 0 || document.hidden || view !== "map") return;
    if (!motionOff) frame = requestAnimationFrame(paint);
    if (!redraw && now - lastDraw < 46) return;
    if (!motionOff) viewTime += Math.min(64, now - lastDraw);
    lastDraw = now;
    redraw = false;
    const t = viewTime / 1000,
      w = stage.clientWidth,
      h = stage.clientHeight,
      dpr = Math.min(2, devicePixelRatio || 1);
    if (
      surface.width !== Math.round(w * dpr) ||
      surface.height !== Math.round(h * dpr)
    ) {
      surface.width = Math.round(w * dpr);
      surface.height = Math.round(h * dpr);
    }
    ink.setTransform(dpr, 0, 0, dpr, 0, 0);
    ink.lineJoin = "round";
    ink.lineCap = "round";
    ink.clearRect(0, 0, w, h);
    const ns = graphNodes(),
      n = ns.length,
      liftLabels = (running || rates.length) && n >= 3,
      raise = liftLabels ? 56 : 0,
      sz = Math.min(
        w / (n <= 4 ? 14.2 : Math.ceil(Math.sqrt(n * 1.5)) * 5.7),
        (h - raise) /
          (n <= 4 ? 8.55 : Math.ceil(n / Math.ceil(Math.sqrt(n * 1.5))) * 4.8),
      ),
      cy = (h - raise) * 0.503 + raise,
      C = Math.cos(yaw),
      S = Math.sin(yaw),
      st = Math.sin(tilt),
      ct = Math.cos(tilt);
    const px = (x, y, z) => {
      const depth = z * C - x * S,
        focal = Math.max(34, n * 6),
        ratio = focal / (focal - depth * ct - y * st);
      return [
        w / 2 + sz * (x * C + z * S) * ratio,
        cy + sz * (depth * st - y * ct) * ratio,
      ];
    };

    for (let k = -18; k <= 18; k++) {
      line(
        [px(k, 0, -20), px(k, 0, 12)],
        k % 4 ? "#5e81c51a" : "#7598df2b",
        0.75,
      );
      line(
        [px(-27, 0, k), px(27, 0, k)],
        k % 4 ? "#5e81c51a" : "#7598df2b",
        0.75,
      );
    }
    for (let i = -10; i <= 10; i += 2)
      for (let j = -10; j <= 10; j += 2) dot(px(i, 0, j), 0.9, "#a7bdf436");
    const loc = ns.map((_, i) => xyz(i, n));
    const edges = [];
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        if (
          n <= 3 ||
          (n === 4 && i + j !== 3) ||
          (n > 4 &&
            Math.hypot(loc[i][0] - loc[j][0], loc[i][1] - loc[j][1]) < 6)
        )
          edges.push([i, j]);
      }
    const annotated = rates.length || running;
    mountRates();
    for (const [i, j] of edges) {
      const a = loc[i],
        b = loc[j],
        bad = [i, j].some((x) => stateOf(x) === "failed");
      const c = bad
        ? "#fd5167"
        : ready()
          ? "#56eada"
          : probing
            ? "#78acff"
            : "#7294df";
      const p1 = px(a[0], 0.08, a[1]),
        p2 = px(b[0], 0.08, b[1]);
      if (annotated) pinRate(i, j, n, p1, p2);
      line([p1, p2], "#030813", 7);
      line([p1, p2], c + "40", 5);
      line([p1, p2], c, 1.45);
      if (!bad && ns[i] && ns[j]) {
        for (let d = 0; d < 2; d++) {
          const f =
            (t * (probing ? 0.62 : 0.31) + 0.22 * i + 0.16 * j + d * 0.54) % 1;
          const u = d ? 1 - f : f,
            v = d ? 1 - Math.max(0, f - 0.09) : Math.max(0, f - 0.09);
          const p = plus(p1, p2, u),
            q = plus(p1, p2, v);
          const flow = ink.createLinearGradient(...q, ...p);
          flow.addColorStop(0, c + "00");
          flow.addColorStop(1, "#e2faff");
          line([q, p], flow, 2.3);
          dot(p, 1.9, "#b8eeff", 8);
        }
      }
    }
    loc
      .map(([x, z], i) => ({ x, z, i, order: z * C - x * S }))
      .sort((a, b) => a.order - b.order)
      .forEach(({ x, z, i, order }) => {
        ink.globalAlpha = ns[i]
          ? 1
          : i === hover || i === focusAt
            ? 0.82
            : 0.48;
        const on = i === hover || i === focusAt,
          light = lightOf(i),
          bad = stateOf(i) === "failed";
        const phase = t * 2.5 + i * 0.48,
          dx = 0.6 + 0.045 * Math.sin(t * 0.78 + i);
        const co = Math.cos(dx),
          si = Math.sin(dx);
        const lift = on ? 0.105 : 0;
        const P = (a, b, c) =>
          px(x + a * co + c * si, b + lift, z + c * co - a * si);
        const pos = px(x, 0, z);
        ink.save();
        ink.translate(...pos);
        ink.scale(1, 0.54);
        const glow = ink.createRadialGradient(0, 0, sz * 0.4, 0, 0, sz * 2.65);
        glow.addColorStop(0, light + (on ? "85" : "47"));
        glow.addColorStop(1, light + "00");
        ink.fillStyle = glow;
        ink.fillRect(-sz * 3, -sz * 3, sz * 6, sz * 6);
        ink.restore();
        const base = (r) =>
          [
            [-1, -0.81],
            [-0.81, -1],
            [0.81, -1],
            [1, -0.81],
            [1, 0.81],
            [0.81, 1],
            [-0.81, 1],
            [-1, 0.81],
          ].map(([a, b]) => px(x + r * a, 0.04, z + r * b));
        poly(base(1.45), "#111f39df", light + "66", 1.2);
        poly(base(1.3), "#0e162b", light, on ? 2 : 1);
        poly(base(1.15), "#192744", "#657fb766");
        if (on || stateOf(i) === "seeking") {
          ink.globalAlpha = 0.35 + 0.32 * Math.cos(phase * 2);
          line([...base(1.54), base(1.54)[0]], light, 1.5);
          ink.globalAlpha = 1;
        }
        const slab = (sx, sz0, bot, top, fg, side, cap, rim) => {
          const f = [
            P(-sx, top, sz0),
            P(sx, top, sz0),
            P(sx, bot, sz0),
            P(-sx, bot, sz0),
          ];
          const r = [
            P(-sx, top, sz0),
            P(-sx, top, -sz0),
            P(-sx, bot, -sz0),
            P(-sx, bot, sz0),
          ];
          const roof = [
            P(-sx, top, -sz0),
            P(sx, top, -sz0),
            P(sx, top, sz0),
            P(-sx, top, sz0),
          ];
          poly(r, grad(r, side, "#080f24"), rim);
          poly(f, grad(f, fg, "#192945"), rim);
          poly(roof, grad(roof, cap, "#354a71"), rim);
        };
        slab(
          1.015,
          0.85,
          0.08,
          0.23,
          "#53688a",
          "#31415e",
          "#516181",
          "#6382ac",
        );
        line(
          [P(1, 0.14, 0.86), P(-1, 0.14, 0.86), P(-1, 0.14, -0.84)],
          light,
          1.6,
        );
        const front = (a, b, l, r, y = 0.826) => [
          P(a, r, y),
          P(b, r, y),
          P(b, l, y),
          P(a, l, y),
        ];
        const levels = 4;
        for (let level = 0; level < levels; level++) {
          const low = 0.24 + level * 0.498,
            high = low + 0.462;
          slab(
            0.98,
            0.82,
            low,
            high,
            "#8398bd",
            "#394b72",
            "#7385a4",
            "#748dba",
          );
          poly(
            front(-0.9, 0.9, low + 0.052, high - 0.054),
            "#0a1428",
            "#12233e",
          );
          poly(
            front(-0.815, 0.43, low + 0.1, high - 0.09),
            "#263754",
            "#7290bd",
            0.45,
          );
          for (let k = 0; k < 14; k++) {
            const u = -0.767 + k * 0.085;
            line(
              [P(u, low + 0.126, 0.835), P(u, high - 0.115, 0.835)],
              "#0a1022",
              Math.max(0.95, sz * 0.046),
            );
          }
          for (const a of [-0.926, 0.925]) {
            line(
              [P(a, low + 0.077, 0.84), P(a, high - 0.075, 0.84)],
              "#a0b7d7",
              2,
            );
            dot(P(a, high - 0.05, 0.84), 0.77, "#e6edff");
          }
          for (let k = 0; k < 3; k++) {
            const active =
              bad ||
              k === 0 ||
              (stateOf(i) === "up" &&
                Math.cos(phase * (1 + level * 0.2) + k * 6 + level * 1.6) >
                  0.1);
            dot(
              P(0.54 + 0.104 * k, low + 0.29, 0.84),
              sz * 0.028,
              active ? light : "#344767",
              active ? 3 : 0,
            );
          }
          line(
            [P(0.52, low + 0.157, 0.85), P(0.775, low + 0.157, 0.85)],
            "#6483bd",
            1,
          );
          for (let k = 0; k < 10; k++) {
            const b = -0.64 + k * 0.137;
            line(
              [P(-0.986, low + 0.09, b), P(-0.986, high - 0.09, b)],
              "#0e172b",
              1.5,
            );
          }
          line(
            [P(-0.99, high - 0.05, 0.78), P(-0.99, high - 0.05, -0.78)],
            "#748fc28a",
            0.6,
          );
        }
        const H = 2.224,
          top = (a, b, r, s) => [
            P(a, H, r),
            P(b, H, r),
            P(b, H, s),
            P(a, H, s),
          ];
        const lid = top(-0.96, 0.96, -0.79, 0.8);
        poly(lid, grad(lid, "#91a6cf", "#354566"), "#b3c8ed", 0.8);
        poly(top(-0.85, 0.85, -0.68, 0.69), "#364965", "#94add4", 0.65);
        for (let z = -0.55; z < 0.6; z += 0.1)
          for (const sign of [-1, 1])
            line([P(sign * 0.55, H, z), P(sign * 0.75, H, z)], "#172840", 1.2);
        const logo = [
          [-0.4, -0.24],
          [-0.21, -0.24],
          [0, 0.113],
          [0.21, -0.24],
          [0.41, -0.24],
          [0.09, 0.27],
          [-0.1, 0.27],
        ];
        poly(
          logo.map(([a, b]) => P(a, H, b)),
          bad ? "#ff7584" : "#c9dcff",
        );
        poly([P(-0.12, H, -0.24), P(0.12, H, -0.24), P(0, H, -0.046)], light);
        ink.globalAlpha = 1;
        const el = $("picks").children[i];
        if (!el) return;
        const high =
          liftLabels && (n === 3 ? i === 0 : n === 4 ? i < 2 : false);
        el.classList.toggle("high", !!high);
        const edge = w < 450 ? 48 : 62,
          lx = Math.max(edge, Math.min(w - edge, pos[0])),
          ly = high
            ? Math.max(5, Math.min(...lid.map((v) => v[1])) - 51)
            : Math.min(h - 46, pos[1] + sz * 0.8 + 6);
        el.style.left = lx + "px";
        el.style.top = ly + "px";
        el.style.setProperty("--bodyH", Math.round(sz * 3.3) + "px");
        el.style.zIndex = 20 + Math.round(order * 2);
      });
  }
  function renderGraph() {
    const ns = graphNodes(),
      n = ns.length;
    const columns = n <= 4 ? 3 : Math.ceil(Math.sqrt(n * 1.5)),
      rows = n <= 4 ? 2 : Math.ceil(n / columns);
    stage.style.minWidth = (n <= 4 ? 0 : columns * 201) + "px";
    stage.style.setProperty(
      "--rowHeight",
      n <= 4 ? "0px" : (rows - 2) * 176 + "px",
    );
    stage.classList.toggle("withRates", !!(rates.length || running) && n >= 3);
    const key = str([ns, deviceSnapshot, perHost, probing]);
    if (key !== graphKey) {
      graphKey = key;
      const buttons = $("picks");
      if (buttons.children.length !== n)
        buttons.replaceChildren(
          ...ns.map((_, i) => {
            const b = document.createElement("button");
            b.className = "pick";
            b.dataset.server = i;
            b.onpointerenter = () => {
              hover = i;
              aim();
            };
            b.onpointerleave = () => {
              hover = -1;
              aim();
            };
            b.onfocus = () => {
              focusAt = i;
              aim();
            };
            b.onblur = () => {
              focusAt = -1;
              aim();
            };
            return b;
          }),
        );
      ns.forEach((h, i) => {
        const b = buttons.children[i],
          state = stateOf(i),
          r = deviceSnapshot[i];
        const label =
          state === "up"
            ? mergeCards([r]).filter((g) => g.state === "空闲").length +
              "/" +
              r.gpus.length +
              " 空闲"
            : state === "failed"
              ? "连接失败"
              : state === "seeking"
                ? "连接中…"
                : "待连接";
        if (!h) {
          b.dataset.state = "slot";
          b.title = "添加工作节点";
          b.innerHTML = "<b>＋ 添加节点</b><span>W" + i + " · 待配置</span>";
          return;
        }
        b.dataset.state = state;
        b.title = h + " · " + (r?.error || label) + " · 点击配置";
        b.innerHTML =
          "<b>" +
          safe(h) +
          "</b><span>" +
          (i ? "W" + i : "HEAD") +
          " · " +
          label +
          "</span>" +
          (perHost[h] ? '<i title="独立配置"></i>' : "");
      });
    }
    aim();
  }
  let dragged = false;
  stage.onpointerdown = (e) => {
    if (e.button !== 0) return;
    dragged = false;
    drag = { x: e.clientX, y: e.clientY, yaw, tilt };
  };
  stage.onpointermove = (e) => {
    if (!drag || e.buttons !== 1) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (!dragged && Math.hypot(dx, dy) < 5) return;
    dragged = true;
    stage.setPointerCapture(e.pointerId);
    yaw = Math.max(-0.3, Math.min(0.3, drag.yaw + dx * 0.0036));
    tilt = Math.max(0.42, Math.min(0.61, drag.tilt + dy * 0.0025));
    aim();
  };
  stage.onlostpointercapture =
    stage.onpointercancel =
    stage.onpointerup =
      () => {
        drag = null;
      };
  stage.onclick = (e) => {
    const b = e.target.closest("[data-server]");
    if (b && (!dragged || e.detail === 0)) {
      const selected = nodes()[+b.dataset.server];
      if (selected) showView("detail", selected);
      else addServer();
    }
  };
  $("resetCam").onclick = () => {
    yaw = 0;
    tilt = 0.56;
    aim();
  };
  $("pauseMotion").onclick = () => {
    motionOff = !motionOff;
    aim();
    renderCluster();
  };
  new ResizeObserver(aim).observe(stage);
  document.addEventListener("visibilitychange", aim);

  function showView(next, h = "") {
    const prior = chosenNode;
    chosenNode = h;
    view = next;
    paneKey = "";
    hover = -1;
    focusAt = -1;
    renderCluster();
    if (next === "map") {
      const i = nodes().indexOf(prior);
      if (i >= 0) $("picks").children[i]?.focus({ preventScroll: true });
    } else $("backMap").focus({ preventScroll: true });
  }
  $("backMap").onclick = () => showView("map");
  $("viewAll").onclick = () => showView("shared");
  $("saveProject").onclick = savePlan;
  $("speed").onclick = () => {
    selectedRate = -1;
    showView("speed");
  };
  $("failBox").onclick = (e) => {
    if (e.target.closest("#retry")) connect(true);
    if (e.target.closest("#fixHost")) parameterEditor(1);
  };
  document.addEventListener("keydown", (e) => {
    if (
      e.key === "Escape" &&
      !$("machinePanel").hidden &&
      view !== "map" &&
      !document.querySelector("dialog[open]")
    )
      showView("map");
  });
  const pairs = () =>
    nodes().flatMap((_, a) =>
      nodes()
        .slice(a + 1)
        .map((_, k) => [a, a + 1 + k]),
    );
  function renderSpeed() {
    const edges = pairs(),
      ns = nodes();
    const rows = edges
      .map(([a, b], i) => {
        const result = rates[i];
        const fmt = (v) => Number(v).toFixed(2);
        const data = result?.error
          ? '<td colspan="3" class="red">' + safe(result.error) + "</td>"
          : result
            ? "<td>" +
              fmt(result.forward) +
              "</td><td>" +
              fmt(result.reverse) +
              "</td><td>" +
              fmt(result.rtt) +
              "</td>"
            : '<td colspan="3">' +
              (activeEdge === i ? "正在传输…" : "待测") +
              "</td>";
        return (
          '<tr class="' +
          (selectedRate === i ? "focusRate" : "") +
          '"><td>' +
          safe(ns[a]) +
          " <span>↔</span> " +
          safe(ns[b]) +
          "</td>" +
          data +
          "</tr>"
        );
      })
      .join("");
    const cost = edges.length * 32,
      done = rates.length;
    $("throughput").innerHTML =
      '<div class="line"><b>' +
      "TCP 双向测速" +
      '</b><small class="ml">' +
      done +
      " / " +
      edges.length +
      " 对</small></div><p>各节点对依次测试，每个方向发送 16 MiB，共 " +
      cost +
      ' MiB 载荷。测速会占用网络和 CPU，建议在空闲时运行。</p><div class="rateWrap"><table><thead><tr><th>节点对</th><th>A → B<br>Gb/s</th><th>B → A<br>Gb/s</th><th>RTT<br>ms</th></tr></thead><tbody>' +
      rows +
      '</tbody></table></div><div class="line rateFoot"><small>' +
      "沿 SSH 登录地址直连 · 单 TCP 流 · 非 RCCL 带宽" +
      '</small><button class="ml ' +
      (running ? "" : "primary") +
      '" id="goTest" ' +
      (stopAfter && running ? "disabled" : "") +
      ">" +
      (running
        ? stopAfter
          ? "正在收尾…"
          : "测完本对后停止"
        : done
          ? "重新测速"
          : "开始测速") +
      "</button></div>";
    $("goTest").onclick = () => {
      if (running) {
        stopAfter = true;
        renderSpeed();
      } else runTests();
    };
  }
  async function runTests() {
    if (!ready() || running) return;
    const id = ++benchID,
      edges = pairs(),
      ns = nodes();
    running = true;
    stopAfter = false;
    rates = [];
    selectedRate = -1;
    showView("map");
    requestAnimationFrame(() => {
      if (!$("machinePanel").hidden) $("machinePanel").scrollTop = 0;
    });
    for (const [i, [a, b]] of edges.entries()) {
      if (id !== benchID || stopAfter) break;
      activeEdge = i;
      renderCluster();
      let row;
      try {
        row = await api("/api/fabric/link", scope([ns[a], ns[b]]));
      } catch (e) {
        row = { error: e.message };
      }
      if (id !== benchID) return;
      rates.push(row);
      activeEdge = null;
      renderCluster();
    }
    if (id === benchID) {
      running = false;
      stopAfter = false;
      activeEdge = null;
      renderCluster();
    }
  }
  function updateViews(multi) {
    const list = nodes(),
      failed = failures(),
      done = deviceSnapshot.filter((d) => d?.gpus).length;
    if (!multi) {
      view = "map";
      if ($("inventory").parentNode === $("shared"))
        $("cluster").after($("inventory"));
      $("inventory").hidden = !ready();
      return;
    }
    if ($("inventory").parentNode !== $("shared"))
      $("shared").append($("inventory"));
    if (!ready() && ["speed", "shared"].includes(view)) view = "map";
    $("connect").disabled = probing || running || list.length < 2;
    $("connect").innerHTML =
      icon(probing || ready() ? "rotate" : "connect") +
      (probing ? "预连接中…" : ready() ? "重新检测" : "预连接集群");
    $("connect").title =
      list.length < 2
        ? "请先添加工作节点"
        : "主节点本地检测，通过 SSH 检测所有工作节点";
    $("connState").textContent = probing
      ? "连接中 " + done + "/" + list.length
      : failed.length
        ? failed.length + " 台失败"
        : ready()
          ? done +
            " 台 · " +
            new Date(stamp).toLocaleTimeString("zh-CN", { hour12: false })
          : "等待连接";
    $("connState").className =
      "ml " + (failed.length ? "red" : ready() ? "mint" : "");
    if (list.length === 1) {
      $("connState").textContent = "待添加节点";
      $("prepare").disabled = true;
    }
    $("addServer").hidden = view !== "map";
    $("addServer").disabled = probing || running;
    $("saveProject").disabled = list.length < 2;
    $("netTitle").textContent = {
      map: "集群拓扑",
      detail: "节点配置",
      shared: "统一选卡",
      speed: "互联测速",
    }[view];
    $("netSummary").textContent =
      view === "map" && list.length > 1 ? list.length + " 台 · 逻辑互联" : "";
    $("netViewport").hidden = view !== "map";
    $("netHint").textContent =
      hostError && !failed.length
        ? hostError
        : running
          ? "测速中 · 已完成 " + rates.length + " 对"
          : view === "map"
            ? rates.length
              ? "TCP 采样" + " · 箭头指向接收端，点击数值看详情"
              : list.length === 1
                ? "点击虚线节点添加 Worker，再预连接集群"
                : "连线表示逻辑关系，流光为示意"
            : view === "detail"
              ? "独立字段会保存到集群方案"
              : "";
    $("dragNote").textContent =
      rates.length || running
        ? "双向吞吐 · Gb/s" + (stage.clientWidth >= 480 ? "　RTT · ms" : "")
        : "拖动旋转 · 点击节点配置";
    $("netSummary").textContent =
      view === "map" && (rates.length || running)
        ? "TCP" + " · Gb/s"
        : $("netSummary").textContent;
    $("netHint").className = hostError && !failed.length ? "red" : "";
    $("viewAll").hidden = view !== "map";
    $("viewAll").disabled = !ready();
    $("speed").hidden = view !== "map";
    $("speed").disabled = !ready();
    $("speed").textContent = running
      ? "测速进度"
      : rates.length
        ? "测速结果"
        : "互联测速";
    $("speed").title = ready() ? "查看测试用量与结果" : "请先连接全部节点";
    $("pauseMotion").textContent = motionOff ? "播放动画" : "暂停动画";
    $("pauseMotion").setAttribute("aria-pressed", motionOff);
    $("backMap").hidden = view === "map";
    $("machinePane").hidden = view !== "detail";
    $("shared").hidden = $("inventory").hidden = view !== "shared";
    $("throughput").hidden = view !== "speed";
    $("failBox").hidden = !failed.length;
    $("failBox").innerHTML = failed.length
      ? failed
          .map(
            (x) =>
              "<div><b>" + safe(x.h) + "</b> · " + safe(x.error) + "</div>",
          )
          .join("") +
        '<div class="line"><button id="retry" ' +
        (probing ? "disabled" : "") +
        '>重试失败节点</button><button class="mini" id="fixHost">管理节点</button></div>'
      : "";
    if (view === "detail") {
      renderPane();
      const i = nodes().indexOf(chosenNode);
      if (deviceSnapshot[i]?.error) $("nodeMessage").className = "red";
      if (deviceSnapshot[i]?.pending)
        $("nodeMessage").textContent = "正在连接此节点…";
    }
    if (view === "map") renderGraph();
    if (view === "speed") renderSpeed();
  }

  $("inherit").onclick = () =>
    modifyHost(chosenNode, { devices: null, root: null, nic: null });
  function localState() {
    const h = chosenNode,
      i = nodes().indexOf(h),
      o = perHost[h] || {},
      gpu = deviceSnapshot[i];
    return {
      h,
      i,
      o,
      gpu,
      model: modelSnapshot[i],
      list: gpu?.gpus ? mergeCards([gpu]) : [],
      paths: o.devices || cfg.container_cfg.devices || [],
    };
  }
  $("localGPUs").onclick = (e) => {
    const b = e.target.closest("[data-local]");
    if (!b || b.disabled) return;
    const { h, list, paths } = localState(),
      path = list[+b.dataset.local].path;
    const next = list
      .filter(
        (g) =>
          g.state === "空闲" &&
          (g.path === path ? !paths.includes(g.path) : paths.includes(g.path)),
      )
      .map((g) => g.path);
    modifyHost(h, { devices: next });
  };
  function updateField(id, key) {
    const v = $(id).value.trim();
    if (key === "root" && v && !v.startsWith("/")) {
      flash("请输入远端绝对路径");
      $(id).value = perHost[chosenNode]?.root || root();
      return;
    }
    modifyHost(chosenNode, { [key]: v || null });
  }
  for (const [id, key] of [
    ["localRoot", "root"],
    ["localNIC", "nic"],
  ]) {
    $(id).onchange = () => updateField(id, key);
    $(id).onkeydown = (e) => {
      if (e.key === "Enter" && !e.isComposing) $(id).blur();
    };
  }
  $("applyNode").onclick = () => {
    const { h, list } = localState();
    modifyHost(h, {
      devices: list.filter((g) => g.state === "空闲").map((g) => g.path),
    });
  };
  function renderPane() {
    const { h, i, o, gpu, model, list, paths } = localState();
    $("nodeName").textContent = h;
    $("level").textContent = o && perHost[h] ? "独立配置" : "继承统一配置";
    $("inherit").disabled = !perHost[h];
    const mismatches = paths.filter(
      (p) => !list.some((g) => g.path === p && g.state === "空闲"),
    );
    const boxes = [...new Set([...mismatches])];
    $("nodeMessage").textContent =
      gpu?.error ||
      (!gpu
        ? "预连接后可选择本机 GPU。"
        : !paths.length
          ? "本机未选卡。"
          : boxes.length
            ? "选卡不可用 · " + boxes.map((x) => x.split("/").pop()).join("、")
            : paths.length < val("tp")
              ? "本机所选设备不足以放下一个 TP 组。"
              : "点击 GPU 仅调整本机，其他节点保持原配置。");
    $("nodeMessage").className =
      gpu && (mismatches.length || gpu.error || paths.length < val("tp"))
        ? "bad"
        : "";
    const key = str([h, list, paths]);
    if (key !== paneKey) {
      const focused = document.activeElement?.dataset.local;
      paneKey = key;
      $("localGPUs").innerHTML = list
        .map((g, j) => {
          const on = paths.includes(g.path);
          return (
            '<button data-local="' +
            j +
            '" aria-pressed="' +
            on +
            '" ' +
            (g.state !== "空闲" ? "disabled" : "") +
            ' title="' +
            safe(g.path) +
            '"><span>' +
            icon(on ? "ok" : "chip") +
            "GPU " +
            String(j).padStart(2, "0") +
            "<em>" +
            g.state +
            "</em></span><small>" +
            mem(g) +
            "</small><small>" +
            safe(g.path.split("/").pop()) +
            "</small></button>"
          );
        })
        .join("");
      if (focused != null)
        $("localGPUs").children[+focused]?.focus({ preventScroll: true });
    }
    if (document.activeElement !== $("localRoot"))
      $("localRoot").value = o.root || root();
    if (document.activeElement !== $("localNIC"))
      $("localNIC").value = o.nic || sharedNIC();
    $("applyNode").textContent = "选中本机空闲卡";
    $("applyNode").disabled = !list.some((g) => g.state === "空闲");
    const found = model?.models?.some((m) => m.name === val("model"));
    $("localInfo").textContent =
      model?.error ||
      (scanning
        ? "正在扫描权重…"
        : model
          ? model.models.length +
            " 个候选目录" +
            (val("model")
              ? found
                ? " · 已找到当前权重"
                : " · 缺少当前权重"
              : "")
          : "权重未检测");
    $("localInfo").className =
      model?.error || (model && val("model") && !found) ? "bad" : "";
  }
  function renderCluster() {
    syncWorkspace();
    const all = nodes(),
      multi = !!cfg.distributed_cfg?.enable;
    $("manyHosts").setAttribute("aria-pressed", multi);
    $("oneHost").setAttribute("aria-pressed", !multi);
    $("oneHost").disabled = probing || running;
    $("cluster").hidden = !multi;

    $("prepare").title = "";
    if (!all.includes(chosenNode) || !multi) {
      if (chosenNode && view === "detail") view = "map";
      chosenNode = "";
    }
    $("idle").hidden = ready() || multi;
    $("export").innerHTML =
      icon("download") + (custom() ? "导出方案" : "导出 JSON");
    $("weights").querySelector("h2").innerHTML =
      icon("box") + (multi ? "共享模型权重" : "模型权重");
    updateViews(multi);
    syncHead();
    if (!multi) return;
    const distinct = all.filter((h) => perHost[h]);
    $("projectWarning").hidden = !custom();
    if (custom()) {
      $("prepare").disabled = true;
      $("export").disabled = false;
      $("export").title = "保留所有节点差异，供本页重新导入";
      $("projectWarning").textContent =
        distinct.length +
        " 台有独立配置。当前 VAP 仅支持统一参数，可保存集群方案并重新导入。恢复继承后可导出标准 JSON。";
      $("prepare").title = "存在独立设置，请先恢复继承";
    } else $("prepare").title = "";
  }
  let generation = 0,
    pollTimer,
    confirmConfig = null,
    posting = false;
  function openRun(title) {
    clearTimeout(pollTimer);
    $("runHeader").textContent = title;
    $("runNote").textContent = "";
    $("console").textContent = "";
    $("stop").hidden = $("submitRun").hidden = true;
    $("review").href = "/public/workspace.html";
    $("review").textContent = "Trace 分析";
    confirmConfig = null;
    $("runner").showModal();
    return ++generation;
  }
  function displayState(state) {
    window.vapDock?.update(state);
    if (!$("runner").open) return;
    $("runHeader").textContent = state.running
      ? state.stop_requested
        ? "正在停止"
        : "实验运行中"
      : state.exit_code === 0
        ? "实验完成"
        : state.exit_code != null
          ? state.failure
            ? "实验失败"
            : "实验已结束 · " + state.exit_code
          : "当前没有运行中的实验";
    $("runNote").textContent =
      state.failure || state.run_dir || "采集过的运行可以在 Trace 分析里打开";
    const coverage = state.phase_coverage;
    if (coverage?.ranges && !state.failure) {
      const labels = {hit: "命中目标", miss: "未命中目标", partial: "仅部分 Rank 命中",
        unknown: "未识别到阶段标记", observed: "已检查阶段"};
      const counts = ["prefill", "decode", "mixed"].map((k) => {
        const [lo, hi] = coverage.ranges[k];
        return modes[k][0] + " " + (lo === hi ? lo : lo + "–" + hi);
      });
      $("runNote").textContent = modeName({capture_mode: coverage.mode}) + " · " +
        labels[coverage.status] + "　|　每 Rank 步数　" + counts.join("　");
    }
    $("stop").hidden = !state.running || state.stop_requested;
    const output = Object.entries(state.logs || {})
      .filter(([, v]) => v?.content)
      .map(([k, v]) => k + "\n" + v.content.slice(-6000))
      .join("\n\n");
    const box = $("console"),
      follow = box.scrollHeight - box.clientHeight - box.scrollTop < 32;
    box.textContent =
      output || (state.running ? "正在等待日志…" : "暂无运行日志");
    if (follow) box.scrollTop = box.scrollHeight;
    if (!state.running && state.exit_code === 0 && state.run_dir) {
      $("review").textContent = "分析本次实验";
      $("review").href =
        "/public/workspace.html?run=" +
        encodeURIComponent(state.run_dir.split("/").pop());
    }
  }
  async function poll(gen) {
    clearTimeout(pollTimer);
    try {
      const state = await api("/api/run/status");
      if (gen !== generation) return;
      displayState(state);
      if (!state.running) return;
    } catch (e) {
      if (gen !== generation) return;
      $("runNote").textContent = e.message;
      if (!$("runner").open) return;
    }
    pollTimer = setTimeout(() => poll(gen), 3000);
  }
  $("runner").onclose = () => {
    confirmConfig = null;
    generation++;
    clearTimeout(pollTimer);
    window.vapDock?.refresh();
  };
  $("runStatus").onclick = () => poll(openRun("运行状态"));
  $("prepare").onclick = async () => {
    if (switchingHead() || posting || custom() || $("prepare").disabled) return;
    const gen = openRun("启动检查"),
      snapshot = clone(cfg);
    const box = $("console");
    box.textContent =
      [
        live.head,
        runName(),
        snapshot.model_cfg.model_name,
        snapshot.container_cfg.devices.join(" · "),
      ].join("   ") + "\n";
    try {
      const state = await api("/api/run/status");
      if (gen !== generation) return;
      if (state.running) {
        displayState(state);
        poll(gen);
        return;
      }
      const checks = [
        ["validate", "实验配置"],
        ["check-ports", "服务端口"],
      ];
      if (snapshot.distributed_cfg?.enable) {
        checks.push(["check-machines", "工作节点"]);
        if (snapshot.clock_probe_cfg?.enabled)
          checks.push(["check-clock-probe", "时钟校准"]);
      }
      checks.push(["check-resources", "权重、镜像与设备"]);
      for (const [path, label] of checks) {
        $("runNote").textContent = "正在检查" + label + "…";
        const data = await api("/api/" + path, snapshot);
        if (gen !== generation) return;
        const details = [
          ...(data.checks || []),
          ...(data.machines || []).map((m) => ({ ...m, ok: m.reachable })),
          ...(data.ports || []).map((p) => ({
            ...p,
            ok: p.available || !p.blocking,
          })),
        ];
        const passed = data.valid === true && details.every((d) => d.ok);
        box.textContent += "\n" + (passed ? "✓ " : "× ") + label + "\n";
        for (const item of [
          ...details,
          ...(data.errors || []),
          ...(data.warnings || []),
        ]) {
          box.textContent +=
            "  " +
            (typeof item === "string"
              ? item
              : [
                  item.name || item.node,
                  item.message || item.error || str(item),
                ]
                  .filter(Boolean)
                  .join(" · ")) +
            "\n";
        }
        if (!passed)
          throw Error(data.message || label + "检查未通过，请返回调整配置。");
      }
      confirmConfig = snapshot;
      $("runNote").textContent =
        "检查通过。确认后将在 " +
        nodes(snapshot).join("、") +
        " 上启动实验并使用所选 GPU。";
      $("submitRun").hidden = false;
    } catch (e) {
      if (gen === generation) $("runNote").textContent = e.message;
    }
  };
  async function control(stop) {
    if (posting || (!stop && (switchingHead() || !confirmConfig))) return;
    const payload = stop ? {} : confirmConfig;
    confirmConfig = null;
    const gen = ++generation;
    posting = true;
    $("stop").hidden = $("submitRun").hidden = true;
    $("runNote").textContent = stop ? "正在请求停止…" : "正在提交实验…";
    try {
      await api(stop ? "/api/run/stop" : "/api/run", payload);
      if (!stop && window.vapDock) {
        $("runner").close();
        window.vapDock.open();
      } else if ($("runner").open) poll(generation);
      else window.vapDock?.refresh();
    } catch (e) {
      if (gen === generation) $("runNote").textContent = e.message;
    } finally {
      posting = false;
    }
  }
  $("submitRun").onclick = () => control(false);
  $("stop").onclick = () => {
    if (window.confirm("停止当前正在运行的实验？")) control(true);
  };
  // Keep the launcher's working state in this tab only. Do not persist the
  // runner, pending actions, authentication or an in-progress speed test.
  const draftKey = "vap.launch.v1";
  const source = JSON.stringify([
    initial.host,
    server.path,
    server.mtime_ns,
    live.roots,
  ]);
  function discardDraft() {
    try {
      sessionStorage.removeItem(draftKey);
    } catch {}
  }
  function saveDraft() {
    const draft = {
      source,
      plan: project(),
      workspace,
      view,
      chosenNode,
      scroll: $(workspace + "Panel").scrollTop,
      filter: $("filter").value,
      detected: ready()
        ? {
            conn,
            stamp,
            deviceSnapshot,
            rates,
            paths: pathsForModels(),
            rows: listed() ? modelSnapshot : null,
            scanning,
            scanError,
          }
        : null,
    };
    // A very large shared model directory may exceed the tab's storage quota.
    // Prefer retaining the user's parameters and GPU snapshot to losing both.
    try {
      sessionStorage.setItem(draftKey, JSON.stringify(draft));
    } catch {
      discardDraft();
      if (!draft.detected) return;
      draft.detected.rows = null;
      draft.detected.scanError = "目录过大，已保留选卡和参数，请重新扫描权重。";
      try {
        sessionStorage.setItem(draftKey, JSON.stringify(draft));
      } catch {}
    }
  }
  function resumeDraft() {
    let draft;
    try {
      draft = JSON.parse(sessionStorage.getItem(draftKey));
      if (!draft || draft.source !== source) return;
      const { special, c } = validatePlan(draft.plan);
      if (!special) return;
      cfg = c;
      $("host").value = host();
      pool = [...new Set([...pool, ...(cfg.container_cfg.devices || [])])];
      perHost = Object.assign(Object.create(null), draft.plan.overrides);
      if (tabNames.includes(draft.workspace)) workspace = draft.workspace;
      if (workspace === "plan" && !narrowScreen.matches)
        workspace = "parameter";
      if (nodes().includes(draft.chosenNode) && draft.view === "detail") {
        view = "detail";
        chosenNode = draft.chosenNode;
      }
      const d = draft.detected;
      if (d && d.conn === target() && Number.isFinite(d.stamp)) {
        verify(d.deviceSnapshot);
        cards = mergeCards(d.deviceSnapshot);
        deviceSnapshot = d.deviceSnapshot;
        conn = d.conn;
        stamp = d.stamp;
        first = false;
        if (Array.isArray(d.rates)) rates = d.rates;
        if (["shared", "speed"].includes(draft.view)) view = draft.view;
        if (d.paths === pathsForModels()) {
          if (d.rows) acceptModels(d.rows);
          scanError = d.scanError || "";
          $("filter").value = draft.filter || "";
        }
      }
      return draft;
    } catch {
      discardDraft();
      forget();
    }
  }
  const draft = resumeDraft();
  draw();
  if (resetCluster)
    flash("已按单节点模式关闭多节点和跨机时钟探测，请核对配置");
  if (draft?.scroll) $(workspace + "Panel").scrollTop = draft.scroll;
  if (ready() && draft?.detected?.scanning) scan();
  if (ready() && Date.now() - stamp > 60000) renew();
  const last = remembered();
  if (last && !ready() && (!draft || [last, ""].includes(host()))) {
    if (host() !== last) {
      const next = clone(cfg);
      next.host = last;
      next.container_cfg.devices = [];
      commit(next, { poolReset: true });
      $("host").value = host();
    }
    connect();
  }
  window.addEventListener("pagehide", saveDraft);
  window.vapAgentDid = (name, { page_config } = {}) => {
    if (page_config) {
      commit(page_config);
      flash("Agent 改了配置，可以撤销");
    }
    if (name === "test_machine") machineTestView.reload();
  };
  window.vapPage = () => ({
    page: "环境配置",
    connected: ready(),
    config: custom() ? undefined : cfg,
    cards: cards.map((c) => c.path || c.node).filter(Boolean),
  });
  if (!window.vapDock) poll(generation);
}
main().catch((e) => {
  $("mode").textContent = "加载失败";
  $("toast").hidden = false;
  $("toast").textContent = e.message;
  console.error(e);
});
