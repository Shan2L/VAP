"use strict";
const $ = (id) => document.getElementById(id);
const PARTS = ["vllm", "bench", "env"];
const TITLES = { vllm: "vLLM 部署", bench: "压测", env: "环境变量" };
const START = ["bench --max-concurrency", "bench --num-prompts"];
const KEY = "vap.batch.v1";
const BASE = "vap.batch.base";
const MARKS = {
  pending: ["排队中", ""],
  running: ["正在跑", "y live"],
  done: ["完成", "y"],
  failed: ["失败", "b"],
  stopped: ["已停止", "w"],
};
const GROUPS = {
  options: "常用",
  Frontend: "接口服务",
  ModelConfig: "模型",
  LoadConfig: "权重加载",
  AttentionConfig: "注意力",
  StructuredOutputsConfig: "结构化输出",
  ParallelConfig: "并行",
  CacheConfig: "KV 缓存",
  OffloadConfig: "卸载",
  MultiModalConfig: "多模态",
  LoRAConfig: "LoRA",
  LoggingConfig: "日志",
  ObservabilityConfig: "监控",
  SchedulerConfig: "调度",
  CompilationConfig: "编译",
  KernelConfig: "算子",
  VllmConfig: "其他",
  "sampling parameters": "采样",
};
const grouped = (name) => GROUPS[name] || name.replace(/ dataset options.*/, " 数据集").replace(/Config$/, "");
const STATES = { running: "正在运行", paused: "已暂停", idle: "已跑完" };

const GLYPHS = {
  folder: "M2 6a2 2 0 0 1 2-2h6l2 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2ZM3 10h18",
  upload: "M12 15V3M7 8l5-5 5 5M4 16v4h16v-4",
  tune: "M3 6h4m4 0h10M3 18h10m4 0h4M7 4h4v4H7zm6 12h4v4h-4z",
  search: "M18 10a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5",
  rotate: "M3 4v6h6m12 10v-6h-6M4 10a8 8 0 0 1 15-2M20 14a8 8 0 0 1-15 2",
  close: "M6 6l12 12M18 6 6 18",
  ok: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M7 12l3 3 7-7",
  copy: "M8 8h12v12H8zM16 8V4H4v12h4",
};
const icon = (name) =>
  `<svg width="16" height="16" viewBox="0 0 24 24" stroke="currentColor" fill="${name === "play" ? "currentColor" : "none"}" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.65" aria-hidden="true"><path d="${GLYPHS[name]}"/></svg>`;
for (const spot of document.querySelectorAll("[data-ico]")) spot.innerHTML = icon(spot.dataset.ico);
// Offered as one-click columns, if the image knows them.
const COMMON = [
  "vllm --max-num-seqs",
  "vllm --max-num-batched-tokens",
  "vllm --gpu-memory-utilization",
  "vllm --max-model-len",
  "vllm --enable-prefix-caching",
  "bench --max-concurrency",
  "bench --num-prompts",
  "bench --request-rate",
  "bench --random-input-len",
  "bench --random-output-len",
];
// Said short, as everybody knows them.
const SIZES = { "--tensor-parallel-size": "TP", "--pipeline-parallel-size": "PP", "--data-parallel-size": "DP", "--enable-expert-parallel": "EP" };
const METRICS = {
  tok_s: ["吞吐 tok/s", 0, 1, 1],
  ttft_ms: ["首 Token s", 2, 1000, -1],
  tpot_ms: ["每 Token ms", 1, 1, -1],
};

// Collection on screen, or a new one that has no id yet.
let item = null;
let draft = [];
let errors = [];
let extra = new Set(START);
let devices = [];
let found = [];
let known = null;
let locked = {};
let shared = {};
let checking = false;
let note = "";
let trouble = "";
// Experiments whose traces are to be compared.
let chosen = [];

const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const num = (value, digits = 0) =>
  value == null
    ? "—"
    : value.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits });
const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
const blank = () => ({ vllm: {}, bench: {}, env: {}, repeat: 1, trace: false });
const untouched = (row) => PARTS.every((part) => !Object.keys(row[part]).length) && +row.repeat === 1 && !row.trace;
const twin = (row) => ({
  ...Object.fromEntries(PARTS.map((part) => [part, { ...row[part] }])),
  repeat: row.repeat,
  trace: Boolean(row.trace),
});
const split = (column) => {
  const at = column.indexOf(" ");
  return [column.slice(0, at), column.slice(at + 1)];
};
const option = (part, name) => known?.[part]?.find((o) => o.name === name);
const show = (value) =>
  value === true ? "开" : value === false ? "关" : value && typeof value === "object" ? JSON.stringify(value) : String(value);

async function api(path, body) {
  const reply = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await reply.json().catch(() => null);
  if (reply.status === 401) location.reload();
  if (!reply.ok || !data) throw Error(data?.message || `请求失败 · HTTP ${reply.status}`);
  return data;
}
const batch = (action, body = {}) => api("/api/batch", { action, ...body });
const target = () => ({ ...(item.id ? { id: item.id } : { config: item.config }), devices });

function say(text, bad = false) {
  $("message").textContent = $("message").title = text;
  $("message").classList.toggle("bad", bad);
}

function keep() {
  try {
    sessionStorage.setItem(
      KEY,
      JSON.stringify({
        id: item?.id,
        fresh: item && !item.id ? { name: item.name, config: item.config } : null,
        draft,
        devices,
        extra: [...extra],
      }),
    );
  } catch {}
}

// --- layouts to try ----------------------------------------------------------

// Every layout for the cards of this machine, filled by the server.
let layouts = null;
let model = {};
let memory = 0;
const planner = { open: true, mode: "cards", counts: null, odd: false, picked: new Map(), own: { tp: 1, pp: 1, dp: 1, ep: false } };
const [TP, PP, DP, EP] = Object.keys(SIZES);
const LOAD = "--max-concurrency";
const called = (p) =>
  (["tp", "pp", "dp"].filter((k) => p[k] > 1).map((k) => k.toUpperCase() + p[k]).join("×") || "TP1") + (p.ep ? " EP" + p.tp * p.dp : "");
const total = () => Math.max(found.length, devices.length);
const even = (n) => (n & (n - 1)) === 0;
const loads = () => {
  const list = $("loads").value.split(/[\s,，、]+/).filter(Boolean).map(Number);
  return list.length && list.every((n) => Number.isInteger(n) && n > 0) ? [...new Set(list)] : null;
};
const rounds = () => (/^[1-9]\d?$/.test($("rounds").value.trim()) ? +$("rounds").value : null);

function rowOf(plan, load) {
  const row = { ...blank(), vllm: { [TP]: plan.tp, [PP]: plan.pp, [DP]: plan.dp }, repeat: rounds() || 1, trace: $("traced").checked };
  if (plan.ep) row.vllm[EP] = true;
  else if (shared.vllm?.[EP]) row.vllm[EP] = false;
  const usual = +shared.bench?.[LOAD], asked = +shared.bench?.["--num-prompts"];
  if (load !== usual) {
    row.bench[LOAD] = load;
    // As many requests per user as in the basic configuration.
    if (usual && asked) row.bench["--num-prompts"] = Math.max(load, Math.round((asked / usual) * load));
  }
  return row;
}
// The same experiment, however it is written.
function same(a, b) {
  const value = (row, part, name) => {
    const v = row[part][name] ?? shared[part]?.[name];
    return v ?? (name in SIZES && name !== EP ? 1 : name === EP ? false : undefined);
  };
  return PARTS.every((part) => [...new Set([...Object.keys(a[part]), ...Object.keys(b[part])])].every((name) => String(value(a, part, name)) === String(value(b, part, name))));
}
// The least every card has to hold. Replicas repeat all weights, but vLLM shares the
// experts of a MoE model among them, also without expert parallelism.
const weight = (p) => (model.weights || 0) / (p.tp * p.pp * (model.experts ? p.dp : 1));
const room = () => memory * (+(shared.vllm?.["--gpu-memory-utilization"] ?? option("vllm", "--gpu-memory-utilization")?.default) || 0.9);
const tooBig = (p) => memory > 0 && weight(p) > room();
const gib = (bytes) => num(bytes / 2 ** 30, 0);
const listed = (row) => [...item.rows, ...draft].some((other) => same(other, row));
const offered = () => {
  if (!layouts) return [];
  const { mode, counts, odd } = planner;
  return layouts.filter((p) => (mode === "all" ? odd || even(p.cards) || p.cards === total() : counts.has(p.cards)) && ($("experts").checked || !p.ep));
};
// What the button would add: layouts that are not in the list yet, or were asked for again.
function wanted() {
  const all = loads();
  if (!all || !rounds()) return [];
  const own = planner.mode === "own";
  return (own ? [planner.own] : offered()).flatMap((plan) => {
    const choice = own ? true : planner.picked.get(called(plan));
    if (choice === false || (choice === undefined && tooBig(plan))) return [];
    return all.map((load) => rowOf(plan, load)).filter((row) => choice || !listed(row));
  });
}

const pick = (label, items, group = "") => `<div class="choice">${group ? `<button class="bare" data-group="${group}" title="全选或全不选">${label}</button>` : `<span>${label}</span>`}<div>${items}</div></div>`;
const box = (attributes, on, text, title = "", tone = "") =>
  `<label class="tick ${tone}" title="${esc(title)}"><input type="checkbox" ${attributes} ${on ? "checked" : ""} />${text}</label>`;

function drawPlanner() {
  $("planner").hidden = !planner.open;
  $("work").hidden = planner.open;
  if (!planner.open) return;
  if (!planner.counts || ![...planner.counts].some((n) => n <= total())) planner.counts = new Set([devices.length || 1]);
  if (document.activeElement !== $("loads") && !$("loads").value) $("loads").value = shared.bench?.[LOAD] ?? "";
  const { mode } = planner, most = total();
  $("fold").hidden = !item.rows.length && !draft.length;
  for (const b of $("modes").children) b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
  $("expertsOn").hidden = mode === "own" || !model.experts;
  $("oddOn").hidden = mode !== "all" || most < 3;
  // Keep the place of the keyboard.
  const at = document.activeElement?.closest("#choices") ? document.activeElement.dataset : null;
  if (mode !== "own" || !$("own")) $("choices").innerHTML = cardRow() + (mode === "own" ? ownRow() : layouts ? layoutRows() : pick("布局", "正在读取…"));
  else $("cards").outerHTML = cardRow();
  if (at) for (const key of ["plan", "count", "card", "group"]) if (at[key]) document.querySelector(`#choices [data-${key}="${CSS.escape(at[key])}"]`)?.focus();
  drawSum();
}
const cardRow = () =>
  `<div class="choice tight" id="cards"><span title="每条实验按需要从前往后取">显卡</span><div>${(found.length ? found : devices)
    .map((path) => box(`data-card="${esc(path)}"`, devices.includes(path), esc(path.replace(/\D+/g, ""))))
    .join("")}</div></div>`;
function layoutRows() {
  const most = total(), all = loads() || [], shown = offered();
  const counts = planner.mode === "all" ? [...new Set(shown.map((p) => p.cards))] : [...planner.counts].filter((n) => n <= most).sort((a, b) => a - b);
  const one = (p, text) => {
    const had = all.length > 0 && all.every((load) => listed(rowOf(p, load))), big = !had && tooBig(p);
    const why = had ? "清单里已经有了，勾上再测一次" : big ? `每张卡至少要放 ${gib(weight(p))} GiB 权重，显存可用 ${gib(room())} GiB` : "";
    return box(`data-plan="${called(p)}"`, planner.picked.get(called(p)) ?? !(had || big), text, why, had || big ? "dim" : "");
  };
  return (
    (planner.mode === "all" ? "" : `<div class="choice tight"><span>卡数</span><div>${Array.from({ length: most }, (_, i) => box(`data-count="${i + 1}"`, planner.counts.has(i + 1), i + 1)).join("")}</div></div>`) +
    counts
      .map((n) => {
        const plans = shown.filter((p) => p.cards === n);
        if (plans.every(tooBig)) return pick(`${n} 卡`, `<span class="dim">放不下，每张卡至少要放 ${gib(Math.min(...plans.map(weight)))} GiB 权重</span>`);
        const plain = plans.filter((p) => !p.ep);
        // The same layouts with expert parallelism stand below, each under its own.
        const second = plain.map((p) => plans.find((x) => x.ep && x.tp === p.tp && x.pp === p.pp && x.dp === p.dp));
        const name = (p) => called({ ...p, ep: false });
        return (
          pick(`${n} 卡`, plain.map((p) => one(p, name(p))).join(""), n) +
          (second.some(Boolean) ? pick("加 EP", second.map((p) => (p ? one(p, name(p)) : "<i></i>")).join(""), n).replace('"choice"', '"choice more"') : "")
        );
      })
      .join("")
  );
}
const ownRow = () =>
  `<div class="choice tight" id="own"><span>布局</span><div>${["tp", "pp", "dp"].map((k) => `<label>${k.toUpperCase()}<input data-own="${k}" value="${planner.own[k]}" inputmode="numeric" /></label>`).join("")}${box('data-own="ep"', planner.own.ep, "EP", "专家并行，只对 MoE 模型有意义")}<span id="need" class="dim"></span></div></div>`;
function drawSum() {
  const rows = wanted(), runs = rows.reduce((sum, row) => sum + row.repeat, 0);
  let wrong = !loads() ? "并发要填大于 0 的整数" : !rounds() ? "轮次要填 1 到 99" : "";
  if (planner.mode === "own") {
    const { tp, pp, dp, ep } = planner.own, cards = tp * pp * dp, kv = model.kv_heads;
    const fine = [tp, pp, dp].every((n) => Number.isInteger(n) && n > 0);
    $("need").textContent = !fine ? "" : tooBig(planner.own) ? `用 ${cards} 张卡，权重放不下` : `用 ${cards} 张卡`;
    const badKv = kv && (tp > kv ? tp % kv : kv % tp);
    wrong ||= !fine
      ? "TP、PP、DP 要填大于 0 的整数"
      : cards > total()
        ? `要 ${cards} 张卡，这台机器只有 ${total()} 张`
        : model.heads % tp
          ? `TP 要能整除 ${model.heads} 个注意力头`
          : badKv
            ? `TP 要和 ${kv} 个 KV 头成整数倍关系`
            : ep && model.experts && model.experts % (tp * dp)
              ? `EP 卡数 ${tp * dp} 要能整除 ${model.experts} 个专家`
              : "";
  }
  $("sum").classList.toggle("n", Boolean(wrong));
  $("sum").textContent = wrong || (rows.length ? `${rows.length} 条，共 ${runs} 次` : layouts || planner.mode === "own" ? "没有新的可加" : "");
  $("fill").disabled = Boolean(wrong) || !rows.length || !known;
}
function fill() {
  const rows = wanted();
  const cards = Math.max(...rows.map((row) => row.vllm[TP] * row.vllm[PP] * row.vllm[DP]));
  // Take more cards if the largest layout needs them.
  for (const path of found) if (devices.length < cards && !devices.includes(path)) devices.push(path);
  draft = [...draft.filter((row) => !untouched(row)), ...rows];
  planner.picked.clear();
  if (planner.mode !== "own") planner.open = false;
  draw();
  check();
  say(`放进清单 ${rows.length} 条，还没有运行`);
}
async function readLayouts() {
  const mine = item;
  layouts = null;
  const reply = await batch("layouts", { ...target(), cards: total() });
  if (item !== mine && item?.id !== mine.id) return;
  ({ layouts, model } = reply);
  drawPlanner();
}
$("planner").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.id === "fill") return fill();
  if (b.id === "fold") {
    planner.open = false;
    return draw();
  }
  else if (b.dataset.mode) {
    planner.mode = b.dataset.mode;
    planner.picked.clear();
    $("choices").innerHTML = "";
  } else if (b.dataset.group) {
    const plans = [...b.parentElement.querySelectorAll("[data-plan]")];
    const on = plans.some((p) => !p.checked);
    for (const p of plans) planner.picked.set(p.dataset.plan, on);
  } else return;
  drawPlanner();
});
$("planner").addEventListener("input", (e) => {
  const { own, count, plan, card } = e.target.dataset, { counts } = planner;
  if (plan) planner.picked.set(plan, e.target.checked);
  if (count) e.target.checked ? counts.add(+count) : counts.size > 1 && counts.delete(+count);
  if (card) {
    const picked = e.target.checked ? [...devices, card] : devices.filter((d) => d !== card);
    if (picked.length) devices = picked;
    drawBasis();
    check();
  }
  if (own) planner.own[own] = own === "ep" ? e.target.checked : Number(e.target.value);
  if (e.target.id === "odd") planner.odd = e.target.checked;
  own ? drawSum() : drawPlanner();
});
$("unfold").onclick = () => {
  planner.open = true;
  draw();
};

// --- table -------------------------------------------------------------------

function columns() {
  const list = new Set(draft.length ? extra : []);
  for (const row of [...item.rows, ...draft])
    for (const part of PARTS) for (const name in row[part]) list.add(`${part} ${name}`);
  for (const name in SIZES) list.delete(`vllm ${name}`);
  return [...list];
}

function basis(part, name) {
  if (shared[part] && name in shared[part]) return show(shared[part][name]);
  const usual = option(part, name)?.default;
  return usual == null ? "默认" : show(usual);
}

function control(part, name, value, attributes) {
  const o = option(part, name);
  const chosen = value === undefined ? "" : show(value);
  const list = o?.kind === "switch" ? ["开", ...(o.off ? ["关"] : [])] : o?.choices;
  const hint = basis(part, name);
  if (list)
    return `<select ${attributes}><option value="">${esc(hint)}</option>${list
      .map((v) => `<option ${v === chosen ? "selected" : ""}>${esc(v)}</option>`)
      .join("")}</select>`;
  return `<input ${attributes} value="${esc(chosen)}" placeholder="${esc(hint.slice(0, 40))}" />`;
}

function put(map, part, name, text) {
  const kind = option(part, name)?.kind;
  if (text === "" && part !== "env") delete map[name];
  else map[name] = kind === "switch" ? text === "开" : text;
}

// The layout of a row in one word.
function layoutOf(row) {
  const value = (name) => row.vllm[name] ?? shared.vllm?.[name];
  const size = (name) => Number(value(name)) || 1;
  return called({ tp: size(TP), pp: size(PP), dp: size(DP), ep: value(EP) === true });
}
const short = (name) => SIZES[name] || name.replace(/^--/, "");
// A run added only for its trace does not change the measured result.
const own = (row) => row.runs.filter((r) => !r.extra);
const traced = (row) => row.runs.find((r) => r.trace_state === "ready");
const result = (row, key) => {
  const all = own(row).filter((r) => r.status === "done" && r[key] != null).map((r) => r[key]);
  return all.length ? mean(all) / METRICS[key][2] : null;
};
const best = (key) => {
  const all = item.rows.map((row) => result(row, key)).filter((v) => v != null);
  return all.length > 1 ? (METRICS[key][3] > 0 ? Math.max(...all) : Math.min(...all)) : null;
};

function outcome(row) {
  const runs = own(row);
  const count = (status) => runs.filter((r) => r.status === status).length;
  const status = ["running", "failed", "stopped", "pending"].find(count) || "done";
  const [text, tone] = MARKS[status];
  const reason = runs.find((r) => r.error)?.error;
  return `<div class="state"><span class="tag ${tone}">${text}${runs.length > 1 ? ` ${count("done")}/${runs.length}` : ""}</span>${
    reason ? `<span class="n" title="${esc(reason)}">${esc(reason)}</span>` : ""
  }</div>`;
}

const FAR = 0.05;
function traceCell(row, number) {
  const at = `data-row="${row.id}"`;
  const ready = traced(row);
  if (ready) {
    const usual = result(row, "tok_s");
    const off = ready.extra && usual ? ready.tok_s / usual - 1 : 0;
    const far = Math.abs(off) > FAR;
    const about = far
      ? `补抓这次的吞吐比原来${off > 0 ? "高" : "低"} ${num(Math.abs(off) * 100)}%，这份 Trace 不一定能解释原来的结果`
      : "打开这次运行的 Trace 分析";
    return `<div class="tools"><label title="勾选两条来对比"><input type="checkbox" data-pick="${row.id}" ${chosen.includes(row.id) ? "checked" : ""} aria-label="第 ${number} 条 参加 Trace 对比" /></label><a class="btn ${far ? "far" : ""}" href="/public/workspace.html?run=${encodeURIComponent(ready.run)}" title="${about}">查看</a></div>`;
  }
  const waiting = row.runs.find((r) => r.trace && ["pending", "running"].includes(r.status));
  if (waiting) return `<small>${waiting.status === "running" ? "正在跑" : "排队中"}</small>`;
  if (!own(row).some((r) => r.status === "done") || row.runs.some((r) => ["pending", "running"].includes(r.status))) return "<small>—</small>";
  const lost = row.runs.find((r) => r.trace);
  const why = lost ? `Trace 没抓到：${lost.trace_error || lost.error || "原因不明"}。` : "";
  return `<div class="tools"><button data-act="trace" ${at} title="${esc(why)}会按同样的参数重跑一次">${lost ? "缺失，补抓" : "补抓"}</button></div>`;
}

const tool = (action, glyph, title, attributes) =>
  `<button data-act="${action}" ${attributes} title="${title}" aria-label="${title}">${icon(glyph)}</button>`;

// Result columns only take space once something has been queued.
const metrics = () => (item.rows.length ? Object.keys(METRICS) : []);

function drawDone(list = columns()) {
  // Keep a reason the user has unfolded.
  const open = new Set([...document.querySelectorAll("#done .state.open")].map((s) => s.closest("tr").dataset.id));
  $("done").innerHTML = item.rows
    .map((row, i) => {
      const waiting = row.runs.every((r) => r.status === "pending");
      const again = row.runs.some((r) => ["failed", "stopped"].includes(r.status));
      const at = `data-row="${row.id}"`;
      return `<tr data-id="${row.id}"><td>${i + 1}</td><td>${outcome(row)}</td><th scope="row">${layoutOf(row)}</th>${list
        .map((column) => {
          const [part, name] = split(column);
          return name in row[part]
            ? `<td class="v">${esc(show(row[part][name]))}</td>`
            : `<td class="v same">${esc(basis(part, name))}</td>`;
        })
        .join("")}<td class="v">${row.repeat}</td><td>${traceCell(row, i + 1)}</td>${metrics()
        .map((key) => {
          const value = result(row, key);
          return `<td class="v ${value != null && value === best(key) ? "top" : ""}">${num(value, METRICS[key][1])}</td>`;
        })
        .join("")}<td><div class="tools">${again ? tool("retry", "rotate", "重跑失败的", at) : ""}${tool("like", "copy", "照着再加一条", at)}${waiting ? tool("remove", "close", "移除", at) : ""}</div></td></tr>`;
    })
    .join("");
  for (const row of $("done").rows) if (open.has(row.dataset.id)) row.querySelector(".state").classList.add("open");
  drawPair();
}

function drawPair() {
  chosen = chosen.filter((id) => item.rows.some((row) => row.id === id && traced(row)));
  const rows = item.rows.filter((row) => chosen.includes(row.id));
  const link = $("pair");
  link.hidden = rows.length !== 2;
  if (link.hidden) return;
  const [a, b] = rows.map((row) => item.rows.indexOf(row) + 1);
  link.textContent = `对比第 ${a} 条和第 ${b} 条的 Trace`;
  link.href = `/public/workspace.html?base=${encodeURIComponent(traced(rows[0]).run)}&run=${encodeURIComponent(traced(rows[1]).run)}`;
}

function drawTable() {
  const list = columns();
  const all = [...item.rows, ...draft];
  $("columns").innerHTML = `<tr><th></th><th>状态</th><th>并行</th>${list
    .map((column) => {
      const [part, name] = split(column);
      const used = all.some((row) => name in row[part]);
      return `<th title="${esc(TITLES[part])} ${esc(name)}，基础配置 ${esc(basis(part, name))}">${esc(short(name))}${used ? "" : `<button class="bare" data-hide="${esc(column)}" title="去掉这一列" aria-label="去掉 ${esc(name)} 列">${icon("close")}</button>`}</th>`;
    })
    .join("")}<th>轮次</th><th title="每条只抓一份，不影响压测成绩">${draft.length ? `<label><input type="checkbox" id="traceAll" ${draft.every((row) => row.trace) ? "checked" : ""} aria-label="全部抓 Trace" />Trace</label>` : "Trace"}</th>${metrics()
    .map((key) => `<th>${METRICS[key][0]}</th>`)
    .join("")}<th></th></tr>`;
  drawDone(list);
  $("draft").innerHTML = draft
    .map((row, i) => {
      const number = item.rows.length + i + 1;
      const changed = PARTS.reduce((sum, part) => sum + Object.keys(row[part]).length, 0);
      return `<tr><td>${number}</td><td data-say="${i}"></td><th scope="row">${layoutOf(row)}</th>${list
        .map((column) => {
          const [part, name] = split(column);
          return `<td>${control(part, name, row[part][name], `data-cell="${i}" data-column="${esc(column)}" aria-label="第 ${number} 条 ${esc(name)}"`)}</td>`;
        })
        .join("")}<td><input class="repeat" data-repeat="${i}" value="${esc(row.repeat)}" aria-label="第 ${number} 条 轮次" /></td><td><input type="checkbox" data-trace="${i}" ${row.trace ? "checked" : ""} aria-label="第 ${number} 条 抓 Trace" /></td>${metrics().map(() => "<td></td>").join("")}<td><div class="tools">${tool("opts", "tune", `全部参数，已改 ${changed} 个`, `data-at="${i}"`)}${tool("copy", "copy", "复制这一条", `data-at="${i}"`)}${tool("drop", "close", "删除", `data-at="${i}"`)}</div></td></tr>`;
    })
    .join("");
  if (!all.length) $("draft").innerHTML = `<tr class="empty"><td colspan="${list.length + metrics().length + 6}">还没有实验</td></tr>`;
  const runs = all.reduce((sum, row) => sum + (+row.repeat || 0), 0);
  $("count").textContent = all.length ? `${all.length} 条，共 ${runs} 次` : "";
  const offer = COMMON.filter((column) => !list.includes(column) && option(...split(column))).slice(0, 5);
  $("offer").hidden = !offer.length;
  $("common").innerHTML = offer.map((column) => `<button data-show="${esc(column)}">${esc(short(split(column)[1]))}</button>`).join("");
  drawErrors();
}

function drawErrors() {
  for (const cell of document.querySelectorAll("[data-say]")) {
    const text = errors[cell.dataset.say];
    cell.innerHTML = `<div class="state">${
      text ? `<span class="tag b">有错</span><span class="n" title="${esc(text)}">${esc(text)}</span>` : text === "" ? `<span class="fine" title="启动前还会用镜像里的 vLLM 再查一遍">${icon("ok")}初查通过</span>` : '<span class="fine">检查中</span>'
    }</div>`;
  }
}

// --- side --------------------------------------------------------------------

function drawControl() {
  const runs = item.rows.flatMap((r) => r.runs);
  const count = (status) => runs.filter((r) => r.status === status).length;
  const wrong = errors.filter(Boolean).length;
  const total = draft.reduce((sum, row) => sum + (Number.isInteger(+row.repeat) ? +row.repeat : 0), 0);
  const [done, failed, left] = ["done", "failed", "pending"].map(count);
  const live = item.state === "running";
  $("subview").hidden = !item.id;
  $("advice").href = item.id ? `/public/recommend.html?id=${item.id}` : "#";
  $("advice").classList.toggle("dim", !done);
  $("control").innerHTML = live
    ? '<button class="link" data-act="pause">跑完这次后暂停</button><button class="link" data-act="stop">立即停止</button>'
    : left ? `<button class="link" data-act="start">继续跑剩下的 ${left} 次</button>` : "";
  $("note").textContent = item.note || "";
  $("gauge").hidden = !live && !left;
  $("gauge").innerHTML = ["done", "failed", "running", "stopped", "pending"].map((s) => (count(s) ? `<i class="${s}" style="flex:${count(s)}"></i>` : "")).join("");
  // An empty collection can be made first and filled later.
  const empty = !draft.length && !item.id, go = $("go");
  go.hidden = !draft.length && !empty;
  go.disabled = !known || (!empty && (checking || (!wrong && !total)));
  go.dataset.act = empty ? "create" : wrong ? "skip" : "add";
  go.textContent = empty ? "创建" : wrong ? `去掉有错的 ${wrong} 条` : checking ? "正在检查…" : `运行 ${total} 次`;
  go.title = empty ? "先建一个空的，以后再加实验" : wrong ? "" : "先用镜像里的 vLLM 检查参数，通过后依次运行";
  const said = !item.id ? [] : !runs.length ? ["还没有实验"] : [item.state !== "idle" && STATES[item.state], `完成 ${done} / ${runs.length}`, failed && `失败 ${failed}`].filter(Boolean);
  $("badge").innerHTML = said.length ? `<span class="tag ${live ? "y live" : item.state === "paused" ? "w" : ""}">${said.map((text) => `<span>${text}</span>`).join("")}</span>` : "";
  $("discard").hidden = !item.id || runs.some((r) => r.status !== "pending");
}

function drawBasis() {
  const c = item.config, version = known?.version.match(/^[\d.]+\d/)?.[0];
  $("about").innerHTML = [c.model_cfg.model_name.split("/").pop(), c.host, version && `vLLM ${version}`, `${devices.length} 张卡`].filter(Boolean).map((text) => `<span>${esc(text)}</span>`).join("");
  $("about").title = `${c.container_cfg.image_name}:${c.container_cfg.image_tag}`;
  $("rebase").hidden = Boolean(item.id);
}

function draw() {
  $("sheet").hidden = $("menu").hidden = !item;
  if (!item) return;
  $("fresh").hidden = !item.id;
  $("title").hidden = !item.id;
  $("name").hidden = Boolean(item.id);
  $("title").textContent = item.name;
  if (document.activeElement !== $("name")) $("name").value = item.name;
  document.title = `VAP · ${item.id ? item.name : "批量实验"}`;
  drawPlanner();
  drawTable();
  drawControl();
  drawBasis();
  keep();
}

// --- checks ------------------------------------------------------------------

let timer = 0;
let round = 0;
function check() {
  clearTimeout(timer);
  const mine = ++round;
  keep();
  if (!known || !draft.length) {
    errors = [];
    drawErrors();
    drawControl();
    return;
  }
  timer = setTimeout(async () => {
    try {
      const reply = await batch("check", { ...target(), rows: sendable() });
      if (mine !== round) return;
      errors = reply.errors;
      say("");
    } catch (error) {
      if (mine !== round) return;
      say(error.message, true);
    }
    drawErrors();
    drawControl();
  }, 350);
}
const sendable = () =>
  draft.map((row) => ({ ...twin(row), repeat: Number.isInteger(+row.repeat) && String(row.repeat).trim() ? +row.repeat : 0 }));

async function add() {
  checking = true;
  const mine = ++round;
  clearTimeout(timer);
  drawControl();
  try {
    const reply = await batch("add", { ...target(), name: item.name, rows: sendable() });
    if (mine !== round) say("清单在检查时改过，启动的是检查时的内容");
    if (reply.errors) {
      errors = reply.errors;
      say("有几条没有通过检查，这一批都还没有启动", true);
    } else {
      note = reply.unsure ? `这个镜像没法提前检查完整配置（${reply.unsure}），已直接启动` : "";
      draft = [];
      errors = [];
      extra = new Set(START);
      accept(reply);
      say(note);
    }
  } catch (error) {
    say(error.message, true);
  }
  checking = false;
  draw();
}

// --- loading -----------------------------------------------------------------

function accept(next) {
  item = next;
  shared = next.shared || shared;
  history.replaceState(null, "", `?id=${next.id}`);
  watch();
}

let clock = 0;
function watch() {
  clearTimeout(clock);
  const active = item?.id && (item.state === "running" || item.rows.some((r) => r.runs.some((x) => x.status === "running")));
  if (!active) return;
  const id = item.id;
  clock = setTimeout(async () => {
    try {
      const next = await batch("get", { id });
      if (item?.id !== id) return;
      item = next;
      drawDone();
      drawControl();
      if (item.state !== "running" && $("message").classList.contains("bad")) say("");
    } catch (error) {
      say(`暂时读不到进度：${error.message}`, true);
    }
    watch();
  }, 3000);
}

async function prepare() {
  known = null;
  trouble = "";
  found = [];
  const mine = item;
  draw();
  const cards = api("/api/fabric/discover", { kind: "gpu", root: "", nodes: [item.config.host], workers: [], key: null })
    .then((rows) => {
      if (item !== mine && item?.id !== mine.id) return;
      const gpus = rows[0]?.gpus || [];
      found = gpus.map((g) => g.path);
      memory = Math.min(...gpus.map((g) => g.total || 0), Infinity);
      if (!Number.isFinite(memory)) memory = 0;
      drawBasis();
    })
    .catch(() => {})
    .then(readLayouts)
    .catch((error) => say(`读不到并行布局：${error.message}`, true));
  say("正在读取镜像里的参数清单，第一次会慢一些…");
  try {
    const reply = await batch("options", target());
    if (item !== mine && item?.id !== mine.id) return;
    ({ options: known, locked, shared } = reply);
    say(note);
  } catch (error) {
    if (item !== mine && item?.id !== mine.id) return;
    trouble = error.message;
    say(`读不到参数清单：${trouble}`, true);
  }
  draw();
  if ($("opts").open) drawOptions();
  check();
  await cards;
}

async function open(id) {
  say("正在读取…");
  const next = await batch("get", { id });
  devices = next.config.container_cfg.devices;
  planner.open = !next.rows.length || new URLSearchParams(location.search).has("add");
  forget();
  accept(next);
  await prepare();
}

function forget() {
  planner.counts = null;
  planner.picked.clear();
  layouts = null;
  $("loads").value = "";
}

function begin(config, rows = []) {
  planner.open = !rows.length;
  forget();
  item = { name: `${config.model_cfg.model_name.split("/").pop()} 批量实验`, config, rows: [], state: "idle" };
  devices = [...(config.container_cfg.devices || [])];
  draft = rows;
  errors = [];
  history.replaceState(null, "", location.pathname);
  clearTimeout(clock);
  return prepare();
}

async function main() {
  let saved = null;
  let base = null;
  try {
    saved = JSON.parse(sessionStorage.getItem(KEY));
    base = JSON.parse(sessionStorage.getItem(BASE));
    sessionStorage.removeItem(BASE);
  } catch {}
  const asked = new URLSearchParams(location.search);
  const id = asked.get("id");
  if (!base && asked.has("new")) {
    const reply = await fetch("/api/config?source=current");
    if (reply.status === 401) return location.assign("/");
    base = (await reply.json()).config;
    if (!base?.host || !base.container_cfg?.devices?.length) return say("先在环境配置里选好机器、模型和显卡，再回来新建 Collection。", true);
    saved = null;
  }
  if (base) return begin(base, saved?.fresh && saved.draft?.length ? saved.draft : undefined);
  if (saved && (saved.draft?.length || saved.fresh) && (!id || id === saved.id)) {
    extra = new Set(saved.extra || START);
    if (saved.fresh) {
      const ready = begin(saved.fresh.config, saved.draft);
      item.name = saved.fresh.name;
      devices = saved.devices;
      return ready;
    }
    draft = saved.draft;
    await open(saved.id);
    devices = saved.devices;
    draw();
    return check();
  }
  if (id) return open(id);
  const { items } = await batch("list");
  if (items.length) return open(items[0].id);
  say("还没有 Collection。先在环境配置里选好机器、模型和显卡，再点“批量实验”。");
}

// --- options dialog ----------------------------------------------------------

const editor = { at: 0, part: "vllm", group: "已设置", query: "", value: null };

function openOptions(at) {
  Object.assign(editor, { at, part: "vllm", group: "已设置", query: "", value: twin(draft[at]) });
  $("seek").value = "";
  drawOptions();
  $("opts").showModal();
}

function drawOptions() {
  const { part, value } = editor;
  const query = editor.query.trim().toLowerCase();
  $("optTitle").textContent = `第 ${item.rows.length + editor.at + 1} 条的参数`;
  $("optTabs").innerHTML = PARTS.map(
    (p) => `<button data-part="${p}" aria-pressed="${p === part}">${TITLES[p]}${Object.keys(value[p]).length ? ` ${Object.keys(value[p]).length}` : ""}</button>`,
  ).join("");
  $("seek").parentElement.hidden = part === "env";
  const undo = (name, own) => `<button class="mini" data-undo="${esc(name)}" ${own ? "" : "hidden"}>恢复</button>`;
  if (part === "env") {
    $("groups").innerHTML = "";
    $("optNote").textContent = "环境变量没有清单可查，写错名字不会报错，请核对";
    const names = [...new Set([...Object.keys(shared.env || {}), ...Object.keys(value.env)])];
    $("list").innerHTML =
      names
        .map((name) => {
          const own = name in value.env;
          return `<div class="opt ${own ? "on" : ""}"><code>${esc(name)}</code><input data-set="${esc(name)}" value="${esc(own ? value.env[name] : shared.env[name])}" aria-label="${esc(name)}" />${undo(name, own)}</div>`;
        })
        .join("") +
      '<div class="opt"><input id="newName" placeholder="变量名" aria-label="新变量名" /><input id="newValue" placeholder="值" aria-label="新变量值" /><button class="mini" id="newAdd">添加</button></div>';
    return;
  }
  $("optOne").disabled = $("optAll").disabled = !known;
  if (!known) {
    $("groups").innerHTML = "";
    $("optNote").textContent = "";
    $("list").innerHTML = trouble
      ? `<div class="wait stuck"><span class="n">读不到参数清单：${esc(trouble)}</span><button data-again>${icon("rotate")}再试一次</button></div>`
      : '<div class="wait">正在从镜像里读取全部参数，第一次大约要半分钟</div>';
    return;
  }
  const all = known[part];
  const used = (o) => o.name in value[part] || o.name in (shared[part] || {});
  const groups = [...new Set(all.map((o) => o.group))];
  $("groups").innerHTML = [["已设置", all.filter(used).length], ["全部", all.length], ...groups.map((g) => [g, all.filter((o) => o.group === g).length])]
    .map(([g, count]) => `<button data-group="${esc(g)}" aria-pressed="${!query && g === editor.group}">${esc(grouped(g))}<i>${count}</i></button>`)
    .join("");
  const lost = !query && editor.group === "已设置" ? Object.keys(value[part]).filter((name) => !option(part, name)) : [];
  const shown = all.filter((o) =>
    query
      ? `${o.names.join(" ")} ${o.help}`.toLowerCase().includes(query)
      : editor.group === "全部" || (editor.group === "已设置" ? used(o) : o.group === editor.group),
  );
  $("optNote").textContent = `清单读自镜像里的 vLLM，共 ${all.length} 个`;
  $("list").innerHTML =
    lost
      .map((name) => `<div class="opt"><code>${esc(name)}</code><span class="n">没有这个参数</span><button class="mini" data-undo="${esc(name)}">去掉</button></div>`)
      .join("") +
    (shown
      .map((o) => {
        const own = o.name in value[part];
        return `<div class="opt ${own ? "on" : ""}"><div><code>${esc(o.name)}</code><p title="${esc(o.help)}">${esc(o.help)}</p></div>${
          locked[part]?.includes(o.name)
            ? "<small>由 VAP 设置</small>"
            : control(part, o.name, value[part][o.name], `data-set="${esc(o.name)}" aria-label="${esc(o.name)}"`)
        }${undo(o.name, own)}</div>`;
      })
      .join("") || (lost.length ? "" : "<p>没有找到这个参数。这里列出的就是这个镜像支持的全部参数。</p>"));
}

$("opts").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if ("again" in b.dataset) {
    run(prepare);
    return drawOptions();
  }
  if (b.dataset.part) Object.assign(editor, { part: b.dataset.part, group: "已设置", query: ($("seek").value = "") });
  else if (b.dataset.group) Object.assign(editor, { group: b.dataset.group, query: ($("seek").value = "") });
  else if (b.dataset.undo) delete editor.value[editor.part][b.dataset.undo];
  else if (b.id === "newAdd") {
    const name = $("newName").value.trim();
    if (!/^[A-Za-z_]\w*$/.test(name)) return $("newName").focus();
    editor.value.env[name] = $("newValue").value;
  } else if (b.id === "optOne" || b.id === "optAll") {
    draft = draft.map((row, i) => (b.id === "optAll" || i === editor.at ? { ...twin(editor.value), repeat: row.repeat, trace: row.trace } : row));
    $("opts").close();
    draw();
    return check();
  } else return;
  drawOptions();
  if (b.dataset.group) $("list").scrollTop = 0;
});
$("opts").addEventListener("input", (e) => {
  if (e.target.id === "seek") {
    editor.query = e.target.value;
    return drawOptions();
  }
  const name = e.target.dataset.set;
  if (!name) return;
  const map = editor.value[editor.part];
  put(map, editor.part, name, e.target.value);
  const box = e.target.closest(".opt");
  box.classList.toggle("on", name in map);
  box.querySelector("[data-undo]").hidden = !(name in map);
});

// --- JSON --------------------------------------------------------------------

let ready = null;
let reading = 0;
function read(wait = 300) {
  const mine = ++reading;
  ready = null;
  $("packGo").disabled = true;
  $("packGo").textContent = "放进清单";
  if (!$("text").value.trim()) return ($("packSay").innerHTML = "");
  setTimeout(async () => {
    if (mine !== reading) return;
    let html;
    try {
      const reply = await batch("import", { ...target(), text: $("text").value });
      if (mine !== reading) return;
      ready = reply;
      const wrong = reply.errors.map((text, i) => [i, text]).filter(([, text]) => text);
      html =
        `<li>识别到 ${reply.rows.length} 条</li>` +
        (wrong.length ? `<li class="n">${wrong.length} 条有错，放进清单后可以逐条改</li>` : "") +
        wrong.slice(0, 5).map(([i, text]) => `<li class="n">第 ${i + 1} 条：${esc(text)}</li>`).join("") +
        reply.notes.map((text) => `<li>${esc(text)}</li>`).join("");
      $("packGo").disabled = false;
      $("packGo").textContent = `放进清单 ${reply.rows.length} 条`;
    } catch (error) {
      if (mine !== reading) return;
      html = `<li class="n">${esc(error.message)}</li>`;
    }
    $("packSay").innerHTML = html;
  }, wait);
}
async function pour(file) {
  if (!file) return;
  $("text").value = file.size > 2e6 ? "" : await file.text();
  read(0);
  if (file.size > 2e6) $("packSay").innerHTML = '<li class="n">文件太大，最多 2 MB</li>';
}
$("take").onclick = () => {
  $("text").value = "";
  read();
  $("pack").showModal();
};
$("text").oninput = () => read();
$("choose").onclick = () => $("file").click();
$("file").onchange = (e) => {
  pour(e.target.files[0]);
  e.target.value = "";
};
for (const kind of ["dragover", "dragleave", "drop"])
  $("pack").addEventListener(kind, (e) => {
    e.preventDefault();
    $("pack").classList.toggle("drag", kind === "dragover");
    if (kind === "drop") pour(e.dataTransfer.files[0]);
  });
$("sample").onclick = () => {
  $("text").value = JSON.stringify(
    {
      experiments: [
        { vllm: { "--max-num-seqs": 64 }, bench: { "--max-concurrency": 64 }, repeat: 2 },
        { vllm: { "--max-num-seqs": 128 }, bench: { "--request-rate": 2 }, env: { GPU_MAX_HW_QUEUES: "2" }, trace: true },
      ],
    },
    null,
    2,
  );
  read(0);
};
$("packGo").onclick = () => {
  if (!ready) return;
  draft = [...draft.filter((row) => !untouched(row)), ...ready.rows];
  if (!item.id && ready.name) item.name = ready.name;
  $("pack").close();
  draw();
  check();
};
$("give").onclick = async () => {
  try {
    const rows = [...item.rows.map(twin), ...sendable()];
    const { data, hidden } = await batch("export", { ...target(), name: item.name, rows });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2) + "\n"], { type: "application/json" }));
    a.download = (item.name.replace(/[\\/:*?"<>|]/g, " ").trim() || "vap") + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    say(`已导出 ${rows.length} 条${hidden.length ? `，${hidden.join("、")} 的值没有写进文件` : ""}`);
  } catch (error) {
    say(error.message, true);
  }
};

// --- collections -------------------------------------------------------------

let records = [];
function drawRecords() {
  const query = $("find").value.trim().toLowerCase();
  $("found").innerHTML =
    records
      .filter((r) => `${r.name} ${r.model} ${r.host}`.toLowerCase().includes(query))
      .map(
        (r) =>
          `<tr data-open="${r.id}" tabindex="0"><td class="l"><b>${esc(r.name)}</b></td><td class="l">${esc(r.model)}</td><td class="l">${esc(r.host)}</td><td>${r.done} / ${r.runs}</td><td><span class="tag ${r.state === "running" ? "y" : r.failed ? "b" : ""}">${r.failed && r.state === "idle" ? `${r.failed} 次失败` : STATES[r.state]}</span></td><td>${esc(r.created.slice(5, 16))}</td></tr>`,
      )
      .join("") || '<tr><td class="l" colspan="6">没有 Collection</td></tr>';
}
$("switch").onclick = async () => {
  try {
    records = (await batch("list")).items;
    $("find").value = "";
    drawRecords();
    $("records").showModal();
  } catch (error) {
    say(error.message, true);
  }
};
$("find").oninput = drawRecords;
$("fresh").onclick = () => run(() => begin(item.config, draft.length ? draft : undefined));
$("found").addEventListener("click", (e) => {
  const id = e.target.closest("[data-open]")?.dataset.open;
  if (!id) return;
  $("records").close();
  draft = draft.filter((row) => !untouched(row));
  errors = [];
  run(() => open(id));
});
$("found").addEventListener("keydown", (e) => {
  if (e.key === "Enter") e.target.click();
});

// --- events ------------------------------------------------------------------

async function run(work) {
  try {
    await work();
  } catch (error) {
    say(error.message, true);
  }
}
const change = (action, body = {}) =>
  run(async () => {
    accept(await batch(action, { id: item.id, ...body }));
    draw();
    check();
  });
const more = (row) => {
  draft.push(row);
  draw();
  check();
};
const actions = {
  more: () => more(draft.length ? twin(draft[draft.length - 1]) : blank()),
  like: (b) => more({ ...twin(item.rows.find((r) => r.id === b.dataset.row)), repeat: 1 }),
  opts: (b) => openOptions(+b.dataset.at),
  copy: (b) => {
    draft.splice(+b.dataset.at + 1, 0, twin(draft[b.dataset.at]));
    draw();
    check();
  },
  drop: (b) => {
    draft.splice(+b.dataset.at, 1);
    errors.splice(+b.dataset.at, 1);
    draw();
    check();
  },
  skip: () => {
    draft = draft.filter((_, i) => !errors[i]);
    errors = [];
    draw();
    check();
  },
  add,
  create: () =>
    run(async () => {
      accept(await batch("create", { name: item.name, config: item.config, devices }));
      draw();
      say("已创建");
    }),
  discard: () =>
    run(async () => {
      await batch("delete", { id: item.id });
      sessionStorage.removeItem(KEY);
      location.assign("/public/recommend.html");
    }),
  start: () => change("start"),
  pause: () => change("pause"),
  stop: () => window.confirm("立即停止正在跑的这一次？它的结果会丢掉。") && change("stop"),
  retry: (b) => change("retry", { row: b.dataset.row }),
  trace: (b) => change("trace", { row: b.dataset.row }),
  remove: (b) => change("remove", { row: b.dataset.row }),
};
$("more").onclick = () => actions.more();
$("go").onclick = (e) => actions[e.currentTarget.dataset.act]();
$("work").addEventListener("click", (e) => {
  if (e.target.matches(".state .n")) return e.target.parentElement.classList.toggle("open");
  const b = e.target.closest("button");
  if (b?.dataset.show) {
    extra.add(b.dataset.show);
    draft.length ? drawTable() : actions.more();
    keep();
    document.querySelector(`[data-column="${b.dataset.show}"]`)?.focus();
  }
  if (b?.dataset.hide) {
    extra.delete(b.dataset.hide);
    drawTable();
    keep();
  }
  if (b?.dataset.act) actions[b.dataset.act](b);
});
$("work").addEventListener("input", (e) => {
  const box = e.target;
  if (box.dataset.pick) {
    // A third choice replaces the older of the two.
    chosen = box.checked ? [...chosen, box.dataset.pick].slice(-2) : chosen.filter((id) => id !== box.dataset.pick);
    for (const other of document.querySelectorAll("[data-pick]")) other.checked = chosen.includes(other.dataset.pick);
    return drawPair();
  }
  if (box.id === "traceAll" || box.dataset.trace) {
    if (box.id === "traceAll") for (const row of draft) row.trace = box.checked;
    else draft[box.dataset.trace].trace = box.checked;
    for (const one of document.querySelectorAll("[data-trace]")) one.checked = draft[one.dataset.trace].trace;
    $("traceAll").checked = draft.every((row) => row.trace);
    drawControl();
    return check();
  }
  if (box.dataset.repeat) draft[box.dataset.repeat].repeat = box.value;
  else if (box.dataset.cell) {
    const [part, name] = split(box.dataset.column);
    extra.add(box.dataset.column);
    put(draft[box.dataset.cell][part], part, name, box.value);
    if (part === "env" && box.value === "") delete draft[box.dataset.cell].env[name];
  } else return;
  check();
});
$("name").oninput = () => {
  item.name = $("name").value;
  keep();
};
$("discard").onclick = () => actions.discard();
// A menu closes when something in it, or anything else, is chosen.
document.addEventListener("click", (e) => {
  for (const menu of document.querySelectorAll("details[open]")) if (!e.target.closest("summary") || !menu.contains(e.target)) menu.open = false;
});
for (const button of document.querySelectorAll("[data-close]"))
  button.onclick = () => button.closest("dialog").close();

// What the agent beside this page may know, and what it changed.
window.vapPage = () =>
  item && {
    page: "批量实验",
    collection: item.id ? { id: item.id, name: item.name, state: item.state } : null,
    config: item.config,
    devices,
    draft: draft.filter((row) => !untouched(row)),
    draft_errors: errors.filter(Boolean),
  };
window.vapAgentDid = (name) => {
  if (!["run_experiments", "control_collection"].includes(name)) return;
  run(async () => {
    if (item?.id) {
      accept(await batch("get", { id: item.id }));
      draw();
    }
    if (name === "run_experiments") say("Agent 启动了实验。如果这里没有，点“切换 Collection”查看");
  });
};

run(main);
