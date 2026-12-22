"use strict";
const $ = (id) => document.getElementById(id);
const esc = (v) =>
  String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
const f = (n, d = 2) => (Number.isFinite(n) ? n.toFixed(d) : "—");
const pct = (v) => (Number.isFinite(v) ? f(v * 100, 1) + "%" : "—");
const num = (id) => $(id).valueAsNumber;
const fact = (a, b) =>
  '<div class="fact"><span>' + esc(a) + "</span><b>" + esc(b) + "</b></div>";
const dc = scalingDecision;
const labels = {
  plan: ["实验计划", "单机多卡 · 每档独立重复，启动前确认资源"],
  analysis: ["扩展分析", "比较相同负载下的实测配置"],
  history: ["运行记录", "查看节点上的计时记录与 Windows 保存的批次"],
};
let info,
  raw,
  source,
  group,
  result,
  goal,
  selected,
  preview,
  page = "plan",
  generation = 0,
  loading = false,
  sim = false;
const devices = new Set(),
  tps = new Set();
const host = () => $("host").value;
const initial = new URLSearchParams(location.search).get("target");
if (["cse8", "cse17", "wsl"].includes(initial)) $("host").value = initial;
const field = (id, label, value = "", min = 1) =>
  "<label>" +
  label +
  '<input type="number" min="' +
  min +
  '" step="any" value="' +
  value +
  '" id="' +
  id +
  '"></label>';
const loads = {
  concurrency: "并发上限",
  requests: "请求总数",
  input: "输入 tokens",
  output: "输出 tokens",
};
$("load").innerHTML = Object.entries(loads)
  .map(([k, v]) => field(k, v))
  .join("");
for (const [id, k] of [
  ["goal", "p"],
  ["limits", "g"],
])
  $(id).innerHTML =
    field(k + "first", "TTFT · 秒", "", 0) +
    field(k + "token", "TPOT · ms", "", 0) +
    field(k + "rate", "每轮达标 %", 95, 0);
function getGoal(k) {
  return {
    ttft_s: num(k + "first"),
    tpot_ms: num(k + "token"),
    attainment: num(k + "rate") / 100,
  };
}
function note(msg = "", bad = false) {
  $("notice").hidden = !msg;
  $("notice").textContent = msg;
  $("notice").className = bad ? "warn" : "";
  if (bad) $("notice").scrollIntoView({ block: "nearest" });
}
async function request(action, data = {}) {
  const response = await fetch("/studio/api", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Vap-Control": "__NONCE__",
    },
    body: JSON.stringify({ target: host(), action, ...data }),
  });
  if (response.status === 401) {
    location.reload();
    throw Error("请重新登录");
  }
  const body = await response.json();
  if (!response.ok) throw Error(body.message || "请求失败");
  return body.data;
}
async function work(fn) {
  if (loading) return;
  loading = true;
  note();
  $("connect").disabled = $("host").disabled = true;
  try {
    await fn();
  } catch (error) {
    note(error.message, true);
  } finally {
    loading = false;
    $("connect").disabled = $("host").disabled = false;
  }
}
function show(name) {
  page = name;
  for (const id of Object.keys(labels)) $(id).hidden = id !== name;
  for (const b of document.querySelectorAll("nav button")) {
    b.classList.toggle("active", b.dataset.page === name);
    b.setAttribute("aria-pressed", b.dataset.page === name);
  }
  $("title").textContent = labels[name][0];
  $("sub").textContent =
    name === "analysis" && source ? source : labels[name][1];
  note();
  window.scrollTo(0, 0);
  if (name === "history") historyList();
}
for (const b of document.querySelectorAll("[data-page]"))
  b.onclick = () => show(b.dataset.page);
$("node").onclick = () =>
  work(async () => {
    const tab = window.open("about:blank", "_blank");
    if (!tab) throw Error("请允许本机主控打开新标签页。");
    tab.opener = null;
    tab.document.title = "VAP · 正在连接";
    tab.document.body.textContent = "正在连接 Linux 工作区…";
    try {
      const { url } = await request("node");
      if (!tab.closed) tab.location.replace(url);
    } catch (err) {
      tab.close();
      throw err;
    }
  });
function model() {
  return info?.models.find((m) => m.name === $("model").value);
}
function renderPlan() {
  const m = model(),
    cards = info?.cards || [],
    free = cards.filter((c) => c.free),
    allowed = cards
      .map((_, i) => i + 1)
      .filter((n) => m?.heads && m.heads % n === 0 && n <= devices.size);
  for (const t of tps) if (!allowed.includes(t)) tps.delete(t);
  $("all").hidden = !free.length;
  $("all").textContent = devices.size === free.length ? "取消全选" : "全选空闲";
  $("pool").textContent = info
    ? cards.length +
      " GPU · " +
      free.length +
      " 空闲 · " +
      devices.size +
      " 已选"
    : "待连接";
  $("cards").innerHTML =
    cards
      .map(
        (c, i) =>
          '<button data-card="' +
          i +
          '" aria-pressed="' +
          devices.has(c.path) +
          '" ' +
          (!c.free ? "disabled" : "") +
          ' title="' +
          esc(c.path) +
          '">GPU ' +
          String(i).padStart(2, "0") +
          '　<span class="' +
          (c.free ? "good" : "warn") +
          '">' +
          (!c.accessible
            ? "无权限"
            : c.used == null || !c.total
              ? "未知"
              : c.free
                ? devices.has(c.path)
                  ? "已选"
                  : "空闲"
                : "占用") +
          "</span><small>" +
          f(c.used == null ? NaN : c.used / 2 ** 30, 1) +
          " / " +
          f(c.total / 2 ** 30, 0) +
          ' GiB</small><meter aria-label="显存占用" class="' +
          (c.free ? "" : "hot") +
          '" value="' +
          (c.used / c.total || 0) +
          '"></meter></button>',
      )
      .join("") ||
    '<div class="blank">' +
      (info
        ? "节点未检测到 GPU，可继续查看历史报告"
        : "连接 Linux 节点后读取显存、权重目录与已有报告") +
      "</div>";
  $("image").textContent = info
    ? "镜像　" + info.image + "　·　" + info.models.length + " 个候选目录"
    : "";
  $("tp").innerHTML = allowed
    .map(
      (t) =>
        '<button data-size="' +
        t +
        '" aria-pressed="' +
        tps.has(t) +
        '">TP' +
        t +
        "</button>",
    )
    .join("");
  $("why").textContent = !info
    ? "请先连接节点"
    : !free.length
      ? "没有空闲设备。等待资源释放后刷新，或切换节点。"
      : !devices.size
        ? "选择空闲 GPU 后生成可选并行度"
        : !m?.heads
          ? "请选择带有注意力头数的模型"
          : m.heads + " 个注意力头 · 可多选不同 TP，按所选设备顺序分配";
  updatePlan();
}
function params() {
  return {
    model: $("model").value,
    cards: [...devices],
    tp: [...tps].sort((a, b) => a - b),
    rounds: num("rounds"),
    goal: getGoal("p"),
    scenario:
      $("freeze").checked && tps.size > 1
        ? { fixed: num("preFixed"), serial: num("preSerial") }
        : null,
    ...Object.fromEntries(Object.keys(loads).map((k) => [k, num(k)])),
  };
}
function updatePlan() {
  const p = params(),
    n = p.rounds * p.tp.length,
    ok =
      Number.isInteger(p.rounds) && p.rounds >= 2 && p.rounds <= 10 && n <= 50;
  const why = !info
    ? "连接节点以创建计划"
    : info.busy
      ? "节点有任务正在运行，结束后请刷新"
      : !devices.size
        ? "请先选择空闲设备"
        : !p.tp.length
          ? "请至少选择一个 TP 档位"
          : !ok
            ? "每档 2–10 轮，批次最多 50 次"
            : !Object.keys(loads).every(
                  (k) => Number.isInteger(p[k]) && p[k] > 0,
                ) || p.requests < p.concurrency
              ? "负载需为正整数，请求数不能小于并发"
              : !dc.validGoal(p.goal)
                ? "请填写服务目标与达标率"
                : "";
  $("preview").disabled = !!why;
  $("sequence").innerHTML =
    '<b class="big">' +
    (n && ok ? n : 0) +
    " <small>次计时</small></b>" +
    fact("目标节点", info?.head || "未连接") +
    fact(
      "设备顺序",
      p.cards.map((path) => path.split("/").pop()).join(", ") || "—",
    ) +
    fact("首轮顺序", p.tp.map((t) => "TP" + t).join(" → ") || "—") +
    fact("每档请求", p.requests > 0 && ok ? p.requests * p.rounds : "—") +
    '<div class="callout">' +
    esc(why || "就绪 · 偶数轮反向执行，全部完成后汇总实测结果。") +
    "</div>";
  if (info)
    try {
      sessionStorage.setItem("draft-" + host(), JSON.stringify(p));
    } catch {}
}
$("plan").oninput = (e) =>
  e.target.id === "model" ? renderPlan() : updatePlan();
function toggle(s, k) {
  s.has(k) ? s.delete(k) : s.add(k);
  renderPlan();
}
$("cards").onclick = (e) => {
  const b = e.target.closest("button");
  if (b && !b.disabled) toggle(devices, info.cards[b.dataset.card].path);
};
$("tp").onclick = (e) => {
  const b = e.target.closest("button");
  if (b) toggle(tps, +b.dataset.size);
};
$("all").onclick = () => {
  const a = info.cards.filter((g) => g.free);
  if (devices.size === a.length) devices.clear();
  else a.forEach((g) => devices.add(g.path));
  renderPlan();
};
function listing() {
  const reports = info?.reports || [];
  $("saved").innerHTML = $("reports").innerHTML =
    reports
      .map(
        (r, i) =>
          '<button class="report" data-report="' +
          i +
          '">' +
          esc(r) +
          "　↗</button>",
      )
      .join("") ||
    "<p>" +
      (info
        ? "此节点尚无报告，可从计时记录生成。"
        : "连接后查看节点报告，或直接导入实测数据。") +
      "</p>";
  $("runs").innerHTML =
    (info?.runs || [])
      .map(
        (r, i) =>
          '<div class="run"><input aria-label="选择运行 ' +
          i +
          '" type="checkbox" data-run="' +
          i +
          '" ' +
          (r.timed ? "" : "disabled") +
          "><div><b>" +
          esc(r.run_dir) +
          "</b><p>" +
          esc(
            [
              r.model,
              r.parallel,
              r.timed ? "计时" : "无可用计时",
              r.rank_traces + " 个 Trace",
            ].join(" · "),
          ) +
          '</p></div><input type="number" aria-label="轮号 ' +
          i +
          '" min="1" placeholder="轮次" id="repeat' +
          i +
          '" ' +
          (r.timed ? "" : "disabled") +
          "></div>",
      )
      .join("") ||
    "<p>" + (info ? "此节点暂无实验" : "请连接节点读取 Linux 记录") + "</p>";
  $("combine").disabled = !info?.runs.some((r) => r.timed);
}
function clear() {
  info = raw = group = result = source = null;
  devices.clear();
  tps.clear();
  $("results").hidden = $("groups").hidden = true;
  $("empty").hidden = false;
  $("export").disabled = true;
  for (const k of [...Object.keys(loads), "model", "pfirst", "ptoken"])
    $(k).value = "";
  $("freeze").checked = false;
  $("preFixed").value = 15;
  $("preSerial").value = 30;
  $("rounds").value = 2;
  $("prate").value = 95;
  $("models").replaceChildren();
  $("connect").textContent = "连接节点";
  renderPlan();
  listing();
}
$("host").onchange = () => {
  clear();
  history.replaceState(null, "", "?target=" + host());
  show("plan");
};
$("connect").onclick = () =>
  work(async () => {
    $("connect").textContent = "连接中…";
    note("正在验证 SSH、读取 GPU 与模型目录…");
    try {
      const data = await request("connect");
      let draft;
      try {
        draft = JSON.parse(sessionStorage.getItem("draft-" + host()));
      } catch {}
      info = data;
      devices.clear();
      tps.clear();
      $("models").replaceChildren(
        ...data.models.map((m) => new Option(m.name, m.name)),
      );
      $("model").value = draft?.model || data.model;
      for (const k of Object.keys(loads))
        $(k).value = draft?.[k] ?? data[k] ?? "";
      if (draft) {
        if (draft.scenario) {
          $("freeze").checked = true;
          $("preFixed").value = draft.scenario.fixed;
          $("preSerial").value = draft.scenario.serial;
        }
        $("rounds").value = draft.rounds ?? 2;
        $("pfirst").value = draft.goal.ttft_s ?? "";
        $("ptoken").value = draft.goal.tpot_ms ?? "";
        $("prate").value = draft.goal.attainment * 100 || 95;
        for (const path of draft.cards)
          if (info.cards.some((g) => g.free && g.path === path))
            devices.add(path);
        draft.tp.forEach((t) => tps.add(t));
      }
      renderPlan();
      listing();
      note();
      if (page === "analysis" && !raw && info.reports.length === 1)
        await readReport(0);
    } catch (e) {
      clear();
      throw e;
    } finally {
      $("connect").textContent = info ? "刷新节点" : "连接节点";
    }
  });
$("preview").onclick = () =>
  work(async () => {
    preview = await request("preview", { params: params() });
    const p = preview.params;
    $("summary").innerHTML =
      fact("节点", preview.head) +
      fact("模型", p.model) +
      fact("容器", preview.image) +
      fact(
        "每轮 SLO",
        p.goal.ttft_s +
          " s · " +
          p.goal.tpot_ms +
          " ms · " +
          pct(p.goal.attainment),
      ) +
      (p.scenario
        ? fact(
            "首轮冻结假设",
            p.scenario.fixed + "% / " + p.scenario.serial + "%",
          )
        : "") +
      fact("设备", p.cards.join(" · ")) +
      fact("并发 / 总数", p.concurrency + " / " + p.requests) +
      fact("输入 / 输出", p.input + " / " + p.output) +
      fact(
        "批次共 " + preview.tasks.length + " 次",
        preview.tasks.map((t) => "TP" + t.tp).join(" → "),
      );
    $("confirm").showModal();
  });
$("cancel").onclick = () => $("confirm").close();
$("start").onclick = () =>
  work(async () => {
    $("confirm").close();
    await request("start", { id: preview.id });
    show("history");
  });
async function historyList() {
  const version = ++generation;
  try {
    const jobs = await request("history");
    if (version !== generation) return;
    $("jobs").innerHTML =
      jobs
        .map(
          (j) =>
            '<div class="job"><b>' +
            esc(j.head) +
            " · " +
            esc(j.status) +
            "</b><p>" +
            esc(j.params.model) +
            " · " +
            new Date(j.created * 1000).toLocaleString() +
            "</p><p>" +
            esc(j.message) +
            "</p><details><summary>" +
            j.tasks.filter((t) => t.status === "完成").length +
            " / " +
            j.tasks.length +
            " 次完成</summary>" +
            j.tasks
              .map((t) =>
                fact("R" + t.repeat + " TP" + t.tp, t.run || t.status),
              )
              .join("") +
            "</details>" +
            (j.status === "完成"
              ? '<button data-archive="' + j.id + '">打开实测报告</button>'
              : j.status === "执行中"
                ? '<button data-halt="' + j.id + '">停止后续下发</button>'
                : "") +
            "</div>",
        )
        .join("") ||
      "<p>尚未提交批次。计划执行后，跨节点记录会保存在本机。</p>";
    if (
      page === "history" &&
      jobs.some((j) => ["执行中", "停排中"].includes(j.status))
    )
      setTimeout(() => {
        if (page === "history" && version === generation) historyList();
      }, 4000);
  } catch (e) {
    note(e.message, true);
  }
}
$("refresh").onclick = historyList;
$("combine").onclick = () =>
  work(async () => {
    const runs = Array.from(
      document.querySelectorAll("[data-run]:checked"),
      (b) => ({
        run: info.runs[b.dataset.run].run_dir,
        repeat: $("repeat" + b.dataset.run).value,
      }),
    );
    if (
      !runs.length ||
      runs.some((r) => !Number.isInteger(+r.repeat) || +r.repeat < 1)
    )
      throw Error("请勾选计时记录并填写每条运行的正整数轮号");
    accept(await request("measure", { runs }), info.head + " · 所选计时");
  });
async function readReport(i) {
  const name = info.reports[i];
  accept(await request("report", { name }), info.head + " · " + name);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b?.dataset.report != null) work(() => readReport(+b.dataset.report));
  if (b?.dataset.archive)
    work(async () =>
      accept(
        await request("archive", { id: b.dataset.archive }),
        "Windows 批次 · " + b.dataset.archive,
      ),
    );
  if (b?.dataset.halt && confirm("只停止后续下发，当前 Linux 任务继续运行。"))
    work(async () => {
      await request("halt", { id: b.dataset.halt });
      await historyList();
    });
});
function front(pts) {
  return pts
    .filter(
      (a) =>
        !pts.some((b) => b.x <= a.x && b.y >= a.y && (b.x < a.x || b.y > a.y)),
    )
    .sort((a, b) => a.x - b.x);
}
function project(base, tps, fix, tt) {
  return tps.map((tp) => {
    const k = tp / base.tp;
    return {
      tp,
      x: base.x * (tt + (1 - tt) / k),
      y: base.y / (fix * k + 1 - fix),
    };
  });
}
function observations() {
  return result.configurations
    .filter((p) => !p.blocked.length)
    .map((p) => ({ tp: p.tp, x: p.ttft_p95_s, y: p.per_gpu }));
}
function baselineNote(p, base) {
  if (!base || p.blocked.length) return "";
  const row = result.configurations.find((v) => v.tp === base.tp);
  const excess = p.output_tps - p.tp * base.y;
  const lead = excess > 0 ? "超过线性参考 " + f(excess) + " tok/s。" : "";
  return (
    '<div class="callout"><b>基线 TP' +
    base.tp +
    " · " +
    esc(lead || "可比性") +
    "</b><br>" +
    esc(dc.health(row)) +
    "</div>"
  );
}
function predictions(pts) {
  if (!sim || !pts.length) return [];
  if (sim === "frozen") return group.reference.points;
  const base = pts.find((p) => p.tp === +$("anchor").value);
  return base &&
    ["fixed", "serial"].every((id) => num(id) >= 0 && num(id) <= 100)
    ? project(
        base,
        pts.map((p) => p.tp),
        num("fixed") / 100,
        num("serial") / 100,
      )
    : [];
}
function draw() {
  const data = observations(),
    actual = front(data),
    est = predictions(data),
    pts = data.concat(est);
  const xMax = Math.max(0.01, ...pts.map((p) => p.x)) * 1.1,
    yMax = Math.max(0.01, ...pts.map((p) => p.y)) * 1.15;
  const x = (p) => 60 + (p.x * 552) / xMax,
    y = (p) => 236 - (p.y * 200) / yMax;
  const line = (a, b, c, d, col = "#27394c", attr = "") =>
    '<line x1="' +
    a +
    '" y1="' +
    b +
    '" x2="' +
    c +
    '" y2="' +
    d +
    '" stroke="' +
    col +
    '" ' +
    attr +
    "/>";
  const text = (a, b, s, anchor = "middle", cls = "") =>
    '<text class="' +
    cls +
    '" x="' +
    a +
    '" y="' +
    b +
    '" text-anchor="' +
    anchor +
    '">' +
    esc(s) +
    "</text>";
  const curve = (a, col, attr = "") =>
    '<polyline fill="none" stroke-width="2.3" stroke="' +
    col +
    '" points="' +
    a.map((p) => x(p) + "," + y(p)).join(" ") +
    '" ' +
    attr +
    "/>";
  let svg =
    '<svg viewBox="0 0 640 277" role="img" aria-label="每卡吞吐与 TTFT P95，左上更优"><defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0 L6 3 0 6" fill="none" stroke="#fed089"/></marker></defs>' +
    text(10, 15, "tok/s/GPU ↑", "start") +
    text(615, 15, "← TTFT P95 (s)", "end");
  for (let i = 0; i <= 4; i++) {
    const a = 60 + i * 138,
      b = 236 - i * 50;
    svg +=
      line(60, b, 612, b) +
      text(51, b + 4, +f((yMax * i) / 4, 1), "end") +
      line(a, 36, a, 236) +
      text(a, 259, +f((xMax * i) / 4, 3));
  }
  svg +=
    curve(actual, "#66dfc8") +
    curve(front(est), "#9eacff", 'stroke-dasharray="6 4"');
  for (const p of est) {
    const q = data.find((t) => t.tp === p.tp);
    svg +=
      '<g data-tp="' +
      p.tp +
      '"><title>TP' +
      p.tp +
      " 推演 · " +
      f(p.y) +
      " tok/s/GPU · " +
      f(p.x, 3) +
      " s</title>" +
      line(
        x(p),
        y(p),
        x(q),
        y(q),
        selected === p.tp ? "#fed089" : "#66738d",
        'stroke-dasharray="3 3" marker-end="url(#arrow)"',
      ) +
      '<rect x="-5" y="-5" width="10" height="10" transform="translate(' +
      x(p) +
      " " +
      y(p) +
      ') rotate(45)" stroke="#a6b3ff" stroke-width="2" fill="#17223a"/></g>';
  }
  data.forEach((p, i) => {
    const a = x(p),
      b = y(p),
      color = actual.includes(p) ? "#68e3ce" : "#859bb7";
    const close = data
      .slice(0, i)
      .filter((q) => Math.abs(x(q) - a) < 42 && Math.abs(y(q) - b) < 27).length;
    const offset = close % 2 ? 24 : -14;
    svg +=
      '<g data-tp="' +
      p.tp +
      '"><title>TP' +
      p.tp +
      " · " +
      f(p.y) +
      " tok/s/GPU · " +
      f(p.x, 3) +
      ' s</title><circle cx="' +
      a +
      '" cy="' +
      b +
      '" r="11" fill="' +
      color +
      '" fill-opacity="' +
      (selected === p.tp ? 0.18 : 0) +
      '" stroke="' +
      (selected === p.tp ? color : "none") +
      '"/><circle fill="' +
      color +
      '" cx="' +
      a +
      '" cy="' +
      b +
      '" r="5"/>' +
      text(a, b + offset, "TP" + p.tp, "middle", "name") +
      "</g>";
  });
  $("chart").innerHTML = pts.length
    ? svg + "</svg>"
    : '<div class="blank">缺少完整计时轮次，请补测。</div>';
  $("legend").innerHTML =
    '<span class="good">● 实测前沿</span><span>● 被支配</span>' +
    (sim
      ? est.length
        ? '<span style="color:#aabaff">◇ 假设前沿</span><span class="warn">→ 与实测的差异</span>'
        : "假设比例需在 0–100%"
      : "") +
    "<span>点击数据点查看依据</span>";
  $("rows").innerHTML = result.configurations
    .map(
      (p) =>
        '<tr data-tp="' +
        p.tp +
        '" class="' +
        (selected === p.tp ? "active" : "") +
        '"><td><button aria-pressed="' +
        (selected === p.tp) +
        '">TP' +
        p.tp +
        "</button></td><td>" +
        f(p.per_gpu) +
        "</td><td>" +
        f(p.ttft_p95_s, 3) +
        " s</td><td>" +
        pct(p.worst) +
        "</td><td>" +
        f(p.goodput_per_gpu, 4) +
        '</td><td class="' +
        (p.passed ? "good" : "warn") +
        '">' +
        (p.blocked.length
          ? "不可比"
          : p.passed == null
            ? "待定"
            : p.passed
              ? "达标"
              : "未达标") +
        "</td></tr>",
    )
    .join("");
  const p = result.configurations.find((p) => p.tp === selected),
    q = est.find((t) => t.tp === selected);
  $("which").textContent = "TP" + selected + " · 偏差调查";
  $("flag").textContent = p.blocked.length
    ? "不可比"
    : actual.some((t) => t.tp === selected)
      ? "实测前沿"
      : "被支配";
  const base = data
    .slice()
    .sort((a, b) => a.tp - b.tp)
    .filter((t) => t.tp < selected)
    .pop();
  const delta =
    q && (sim === "frozen" || selected !== +$("anchor").value)
      ? fact("推演每卡吞吐", f(q.y) + " tok/s") +
        fact("实测偏差", pct(p.per_gpu / q.y - 1)) +
        fact("TTFT 差值", f((p.ttft_p95_s - q.x) * 1000, 1) + " ms")
      : "";
  $("inspect").innerHTML =
    fact("总吞吐", f(p.output_tps) + " tok/s") +
    fact("计时轮次", p.runs.length) +
    fact("吞吐波动", f(p.spread_pct) + "%") +
    (base && !p.blocked.length
      ? fact("相对 TP" + base.tp + " 效率", pct(p.per_gpu / base.y))
      : "") +
    delta +
    baselineNote(p, base) +
    '<div class="callout">当前 TP' +
    selected +
    " · " +
    esc(dc.health(p)) +
    "</div><p>" +
    esc(
      p.blocked.join(" · ") ||
        (q
          ? "假设仅供归因，不代表可回收时间。"
          : "相对效率按两档每卡吞吐之比计算。"),
    ) +
    "</p>" +
    p.runs
      .map((r) => fact("轮次 " + r.repeat + " · " + pct(r.attainment), r.id))
      .join("");
}
function configureGoal() {
  const g = raw.goal;
  for (const [id, v] of Object.entries({
    gfirst: g?.ttft_s,
    gtoken: g?.tpot_ms,
    grate: g ? +f(g.attainment * 100, 6) : null,
  })) {
    $(id).value = v ?? "";
    $(id).disabled = !dc.editable(group);
  }
  recalculate(true);
}
function recalculate(reset = false) {
  const can = dc.editable(group),
    next = getGoal("g");
  goal = can ? (dc.validGoal(next) ? next : null) : raw.goal;
  result = dc.evaluate(group, goal);
  $("goalHint").textContent = !can
    ? "报告缺少逐请求延迟，仅使用报告原目标。"
    : !goal
      ? "请填齐门槛。无有效目标时仅显示实测分布。"
      : "每轮独立判断。目标调整不改变原始实测前沿。";
  const count = observations().length;
  $("stats").innerHTML = [
    [
      "最少达标卡数",
      result.min_tp
        ? "TP" + result.min_tp
        : goal
          ? count
            ? "未达标"
            : "证据不足"
          : "未设目标",
    ],
    ["每卡有效吞吐最高", result.best_tp ? "TP" + result.best_tp : "—"],
    ["可比配置 / 全部", count + " / " + result.configurations.length],
  ]
    .map(([k, v]) => "<div>" + k + "<b>" + v + "</b></div>")
    .join("");
  for (const id of ["a", "b"]) {
    const v = reset ? "" : $(id).value;
    $(id).replaceChildren(
      new Option("选择实测 Run ID", ""),
      ...Array.from(
        result.instances.values(),
        (r) => new Option("TP" + r.tp + " · " + r.id, r.id),
      ),
    );
    $(id).value = v;
  }
  if (reset) {
    const opts = observations().sort((a, b) => a.tp - b.tp);
    $("anchor").replaceChildren(
      ...opts.map((p) => new Option("TP" + p.tp, p.tp)),
    );
    selected = result.min_tp || opts[0]?.tp || result.configurations[0].tp;
    $("simulation").disabled = opts.length < 2;
  }
  savings();
  draw();
}
function savings() {
  const a = $("a").value,
    b = $("b").value,
    n = num("volume"),
    price = num("price");
  const r = dc.cost(result, a, b, {
    volume: n,
    billing: "gpu",
    rate: price,
    otherA: 0,
    otherB: 0,
    invest: 0,
  });
  $("savings").textContent =
    r.reason ||
    (!Number.isSafeInteger(n) || n <= 0
      ? "请填写有效月合格请求数"
      : Number.isFinite(r.hours)
        ? "月卡时节省 " +
          f(r.hours) +
          " GPU·h" +
          (Number.isFinite(r.net) ? "　·　估算月节省 " + f(r.net) : "") +
          "。按同一业务量折算，负值表示成本增加。"
        : "缺少可比计时");
  return { a, b, monthly: n, price, ...r };
}
function mode(value) {
  sim = value;
  const frozen = value === "frozen";
  $("assume").hidden = value !== true;
  $("basis").hidden = !frozen;
  $("frozen").classList.toggle("active", frozen);
  if (frozen)
    $("basis").textContent =
      "单轮校准 · " +
      group.reference.run +
      " · 吞吐不可扩展 " +
      group.reference.fixed +
      "% · TTFT 固定 " +
      group.reference.serial +
      "%。未做硬件定标。";
  $("simulation").classList.toggle("active", value === true);
  $("pareto").classList.toggle("active", !value);
}
function choose() {
  group = raw.groups[+$("groups").value];
  const ref = group.reference;
  $("frozen").hidden = !(
    ref?.method === "Amdahl sensitivity v1" &&
    Array.isArray(ref.points) &&
    ref.points.length === group.configurations.length &&
    ref.points.every(
      (x) =>
        Number.isSafeInteger(x.tp) &&
        Number.isFinite(x.x) &&
        Number.isFinite(x.y) &&
        group.configurations.some(
          (p) =>
            p.tp === x.tp &&
            !p.blocked.length &&
            p.runs.some((r) => r.id === ref.run || p.tp !== ref.anchor),
        ),
    )
  );
  $("fixed").value = 15;
  $("serial").value = 30;
  $("volume").value = 1000000;
  $("price").value = "";
  mode(false);
  configureGoal();
}
function accept(d, name) {
  if (
    d.schema_version !== 1 ||
    !Array.isArray(d.groups) ||
    !d.groups.length ||
    (d.goal && !dc.validGoal(d.goal))
  )
    throw Error("需要有效的 VAP scaling.json v1");
  for (const g of d.groups) {
    if (
      !g.workload ||
      !g.configurations?.length ||
      g.configurations.length > 50
    )
      throw Error("缺少可用配置或配置超过 50 项");
    dc.validate(g);
    for (const p of g.configurations)
      if (
        !Number.isSafeInteger(p.tp) ||
        p.tp < 1 ||
        !Array.isArray(p.blocked) ||
        !Array.isArray(p.runs) ||
        !Number.isFinite(p.per_gpu) ||
        p.per_gpu <= 0 ||
        (!p.blocked.length &&
          !(Number.isFinite(p.ttft_p95_s) && p.ttft_p95_s >= 0))
      )
        throw Error("实测指标无效");
    dc.evaluate(g, d.goal);
  }
  raw = d;
  source = name;
  $("groups").replaceChildren(
    ...d.groups.map(
      ({ workload: w }, i) =>
        new Option(
          w.model +
            " · " +
            w.hardware +
            " · C" +
            w.concurrency +
            " · " +
            w.input_tokens +
            " → " +
            w.output_tokens +
            " tokens",
          i,
        ),
    ),
  );
  $("groups").hidden = $("results").hidden = $("export").disabled = false;
  $("empty").hidden = true;
  choose();
  show("analysis");
}
$("results").onclick = (e) => {
  const hit = e.target.closest("[data-tp]");
  if (hit) {
    selected = +hit.dataset.tp;
    draw();
  }
};
$("limits").oninput = () => recalculate();
$("restore").onclick = configureGoal;
$("assume").oninput = draw;
$("frozen").onclick = () => {
  mode("frozen");
  draw();
};
$("simulation").onclick = () => {
  mode(true);
  draw();
};
$("pareto").onclick = () => {
  mode(false);
  draw();
};
$("groups").onchange = choose;
for (const k of ["a", "b", "volume", "price"]) $(k).oninput = savings;
$("import").onclick = () => $("file").click();
$("file").onchange = () =>
  work(async () => {
    const file = $("file").files[0];
    $("file").value = "";
    if (!file) return;
    if (file.size > 33554432) throw Error("报告超过 32 MiB");
    accept(JSON.parse(await file.text()), "本地导入 · " + file.name);
  });
$("export").onclick = () => {
  const points = observations();
  const records = {
    version: 1,
    source,
    created: new Date().toISOString(),
    workload: group.workload,
    goal,
    configurations: result.configurations.map((p) => ({
      tp: p.tp,
      eligible: !p.blocked.length,
      passed: p.passed,
      worst: p.worst,
      per_gpu: p.per_gpu,
      ttft_p95_s: p.ttft_p95_s,
      goodput_per_gpu: p.goodput_per_gpu,
      runs: p.runs.map(({ id, repeat, seconds, attainment, output_tps }) => ({
        id,
        repeat,
        seconds,
        attainment,
        output_tps,
      })),
    })),
    frontier: front(points).map((p) => p.tp),
    scenario:
      sim === "frozen"
        ? group.reference
        : sim
          ? {
              method: "sensitivity only; x=TTFT P95 seconds, y=tokens/s/GPU",
              anchor: +$("anchor").value,
              fixed_pct: num("fixed"),
              serial_pct: num("serial"),
              points: predictions(points),
            }
          : null,
    roi: savings(),
  };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(records, null, 2)], { type: "application/json" }),
  );
  a.download = "VAP-review-" + Date.now() + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
clear();
show("plan");
