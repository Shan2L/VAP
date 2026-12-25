const $ = (s) => document.getElementById(s),
  esc = (x) =>
    String(x)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
const f = (x, n = 2) => Number(x).toFixed(n),
  sign = (x, n = 2) => (x > 0 ? "+" : "") + f(x, n),
  pct = (a, b) => (a ? sign((b / a - 1) * 100, 1) + "%" : "—"),
  sum = (o) => Object.values(o).reduce((a, b) => a + b, 0);
const dims = {
    compute: "计算",
    communication: "暴露通信",
    pipeline: "流水线",
    idle: "空闲",
  },
  colors = {
    compute: "#779dff",
    communication: "#ffaf65",
    pipeline: "#b397ff",
    idle: "#657590",
    comm_xfer: "#ffb05e",
    comm_wait: "#ea819e",
    gemm: "#7ea6ff",
    attention: "#b397ff",
    moe: "#5fb8ff",
    linear: "#c3d36b",
    other: "#6dd8c9",
    overlap: "#47e2c7",
    pp_xfer: "#df9bfd",
    bubble: "#884db9",
    comm_unmatched: "#ffd48b",
    memcpy: "#4ddfff",
  };
let a = "a",
  b = "b",
  tab = 0,
  ref = false,
  metric = "exposed_comm_us",
  pos = 0,
  filter = "",
  sort = "absolute",
  chosen = null,
  refs = [],
  evidence = [];
const tp = (s) =>
    (payload.single ? "" : s.toUpperCase()) +
    " " +
    String(payload.comparison[s].parallel)
      .replace(/[^A-Za-z0-9 .+×_/-]/g, "")
      .slice(0, 36),
  parts = (s) => D.pillars[s],
  total = (s) => D.round_us[s],
  reference = () => D.pillars.ideal;
const ms = (v) => f(v / 1000) + " ms",
  sm = (v) => sign(v / 1000) + " ms",
  point = (x, c) => '<i style="--color:' + c + '"></i>' + x;
function record(title, sub, rows, body, extra = {}) {
  return {
    title,
    sub,
    rows,
    body,
    tab,
    ref,
    metric,
    pos,
    a,
    b,
    phase: $("phase").value,
    peerSide,
    peerIdx,
    ...extra,
  };
}
function keyOf(r) {
  return [
    r.phase,
    r.peerSide,
    r.peerIdx,
    r.title,
    r.sub,
    r.a,
    r.b,
    r.tab,
    r.ref,
    r.metric,
    r.rows,
  ].join("|");
}
function bind(r) {
  evidence.push(r);
  return ' data-item="' + (evidence.length - 1) + '"';
}
function pill(names, sel, id) {
  return (
    '<div class="seg" id="' +
    id +
    '">' +
    names
      .map(
        (s, i) =>
          '<button aria-pressed="' + (i === sel) + '">' + s + "</button>",
      )
      .join("") +
    "</div>"
  );
}
function handlePill(id, fn) {
  Array.from($(id).children).forEach((el, i) => (el.onclick = () => fn(i)));
}
function mark() {
  const k = chosen && keyOf(chosen);
  document
    .querySelectorAll("[data-item]")
    .forEach((x) =>
      x.classList.toggle(
        "picked",
        !!k && keyOf(evidence[+x.dataset.item]) === k,
      ),
    );
}
function inspect(r) {
  chosen = r;
  mark();
  $("notes").setAttribute("aria-pressed", false);
  $("details").setAttribute("aria-pressed", true);
  $("findings").hidden = true;
  $("inspect").hidden = false;
  $("inspect").innerHTML =
    '<div class="eyebrow">' +
    esc(r.sub) +
    "</div><h2>" +
    esc(r.title) +
    "</h2>" +
    (r.value
      ? '<div class="big" style="color:' +
        (r.tint || "var(--blue)") +
        '">' +
        esc(r.value) +
        "</div>"
      : "") +
    "<dl>" +
    r.rows
      .map(
        ([k, v]) => "<div><dt>" + esc(k) + "</dt><dd>" + esc(v) + "</dd></div>",
      )
      .join("") +
    "</dl><p>" +
    esc(r.body) +
    "</p>" +
    (r.jump != null
      ? '<button class="wide" id="jump">' +
        [
          "查看时间归因",
          "查看代表步 Trace",
          "按 Rank 查看",
          "逐层查看",
          "检查 Kernel",
          "查看通信对照",
        ][r.jump] +
        "　→</button>"
      : "") +
    ((r.eventID != null && [1, 5, 7, 8].includes(r.tab)) || r.range
      ? '<button id="openEvents" class="wide">查看源事件　↗</button>'
      : "") +
    (r.search
      ? '<button id="findKernel" class="wide">在源事件中查找　↗</button>'
      : "") +
    '<button id="attach" class="quiet wide">✧ 问 Agent</button>';
  if ($("openEvents")) $("openEvents").onclick = () => eventBrowser.open(r);
  if ($("findKernel"))
    $("findKernel").onclick = () => {
      const index = D.timeline.b.ranks.findIndex((t) => t.rank === r.rank);
      eventBrowser.restore({
        index: Math.max(0, index),
        search: r.search.slice(0, 256),
      });
      openTab(6);
    };
  if ($("jump"))
    $("jump").onclick = () => {
      if (r.s && r.jump === 1) {
        const index = [a, b]
          .flatMap((s) => (D.timeline[s]?.ranks || []).map((t) => [s, t.rank]))
          .findIndex(([s, k]) => s === r.s && k === r.rank);
        if (index < 0 || (!payload.single && !D.timeline.a) || !D.timeline.b) {
          openTab(1);
          return;
        }
        interval = null;
        start = 0;
        width = windowMax;
        openTab(1);
        const data = singleTrack(index, r.eventWindow);
        interval = data;
        if (r.eventWindow) {
          const [x, y] = r.eventWindow;
          width = Math.min(windowMax, Math.max(150, (y - x) * 3));
          start = Math.max(0, Math.min(windowMax - width, (x + y - width) / 2));
          interval.zoom = [start, width];
        }
        drawMain();
        $("box")?.scrollIntoView({ block: "nearest" });
      } else openTab(r.jump);
    };
  $("attach").onclick = () => askAgent(r);
  $("inspect").scrollTop = 0;
}
function partRecord(k) {
  const x = (ref ? reference() : parts(a))[k],
    y = parts(b)[k],
    gap = y - x;
  const basis = ref ? "缩放参考" : tp(a);
  const rows = [
    [basis, ms(x)],
    [tp(b), ms(y)],
    ["差额", sm(gap)],
    ["目标占比", f((y / total(b)) * 100, 1) + "%"],
  ];
  const avg = (s, name) =>
    D.ranks[s].reduce((v, r) => v + r.values[name], 0) / D.ranks[s].length;
  if (k === "communication" && D.ranks.a.length && D.ranks.b.length)
    rows.push(
      ["传输变化", sm(avg(b, "comm_xfer") - avg(a, "comm_xfer"))],
      ["等待变化", sm(avg(b, "comm_wait") - avg(a, "comm_wait"))],
    );
  const text = {
    pipeline: "流水线时间包含跨阶段传输和气泡。检查各阶段负载及微批依赖。",
    communication:
      "传输与等待按各 Rank 取平均。对照不同 Rank 的等待时间，可以缩小需要检查的范围。单凭等待时长无法确定责任节点。",
    compute: ref
      ? "参考模型按 TP 比例缩放基线计算时间。核对 GEMM 形状、调用次数和 Attention 路径，才能解释偏差。"
      : "计算包含 GEMM、Attention 和其他计算。切换到逐层对比可检查变化是否集中在少数层。",
    idle: "空闲时间按采集窗口统计。需要结合 CPU 下发、同步和调度记录，才能确认空隙的来源。",
  }[k];
  return record(
    dims[k],
    basis + " → " + tp(b) + " · 每 token 每 GPU",
    rows,
    text,
    {
      value: sm(gap),
      tint: gap > 0 ? "var(--amber)" : "var(--mint)",
      jump: k === "communication" ? 2 : k === "compute" ? 3 : 1,
    },
  );
}
const billNames = {
    comm_xfer: "通信传输",
    comm_wait: "等其他卡",
    moe: "MoE",
    linear: "线性注意力",
    attention: "Attention",
    gemm: "GEMM",
    other: "其他计算",
    bubble: "流水线气泡",
    idle: "GPU 空闲",
    stalls: "被其他请求的 prefill 打断",
    unexplained: "未解释",
  },
  factorNames = {
    parallel: "并行方式",
    runner: "执行器",
    devices: "使用的卡",
    image_tag: "镜像",
    image_name: "镜像名",
    environment: "环境变量",
  };
function hardwareState(side, state, slow) {
  const line = (bad, text) =>
    '<p class="' + (bad ? "cost" : "explain") + '">' + esc(side.toUpperCase() + " 的卡：" + text) + "。</p>";
  if (!state)
    return line(slow.length, [...slow, "没有做过硬件测试，不能排除硬件问题"].join("；"));
  const found = state.faults.map((x) => x.text);
  return line(
    found.length,
    (found.join("；") || "硬件测试未发现异常") +
      (state.slow_link_ms ? "。慢链路约占每 token " + f(state.slow_link_ms) + " ms" : "") +
      "。测于 " + state.measured,
  );
}
function gapBill() {
  const g = payload.comparison.gap;
  if (!g || payload.comparison_issues.length || $("phase").value !== "decode")
    return "";
  const top = Math.max(0.001, ...g.lines.map((l) => Math.abs(l.delta))),
    seconds = (s, k) => f(g.requests[s][k] / 1000, 1),
    cls = (v) => (v > 0 ? "cost" : "good"),
    calls = g.calls,
    names = g.factors.map(
      (x) =>
        (factorNames[x.key] || x.key) +
        (x.names ? "（" + x.names.join("、") + "）" : "") +
        (x.a != null && x.b != null ? "（" + x.a + " → " + x.b + "）" : ""),
    ),
    slow = (s) => {
      const cards = g.facts[s].cards || [],
        speed = (c) => c.link_gt_s * c.link_width,
        best = Math.max(0, ...cards.map(speed));
      return cards
        .filter((c) => speed(c) && speed(c) < best)
        .map((c) => c.pci + " 只有 x" + c.link_width + " " + c.link_gt_s + " GT/s");
    };
  return (
    '<div class="block gapBill"><div class="row"><h2>差距账单</h2><small class="ml">每输出一个 token · ms</small></div><p><b>' +
    f(g.output_tok_s.a, 1) + " → " + f(g.output_tok_s.b, 1) +
    " tok/s</b>　首 token " + seconds("a", "first_token_ms") + " → " +
    seconds("b", "first_token_ms") + " s，其余 token " +
    seconds("a", "decode_ms") + " → " + seconds("b", "decode_ms") + " s</p>" +
    (g.closed
      ? ""
      : '<p class="cost">请求时间推算不出实测吞吐，负载不稳定或有排队，下面的拆分仅供参考。</p>') +
    '<div class="tableScroll"><table><thead><tr><th>项目</th><th>A</th><th>B</th><th>差值</th><th></th></tr></thead><tbody>' +
    g.lines
      .map(
        (l) =>
          "<tr><td>" + esc(billNames[l.key] || l.key) + "</td><td>" + f(l.a) +
          "</td><td>" + f(l.b) + '</td><td class="' + cls(l.delta) + '">' +
          sign(l.delta) + '</td><td><i class="' + cls(l.delta) +
          '" style="width:' + (Math.abs(l.delta) / top) * 100 + '%"></i></td></tr>',
      )
      .join("") +
    "</tbody><tfoot><tr><th>平均 TPOT</th><th>" + f(g.tpot_ms.a) + "</th><th>" +
    f(g.tpot_ms.b) + '</th><th class="' + cls(g.gap_ms) + '">' + sign(g.gap_ms) +
    "</th><th></th></tr></tfoot></table></div>" +
    (calls.a && calls.b
      ? "<p>单次跨卡通信：传输 " + f(calls.a.xfer_us, 0) + " → " +
        f(calls.b.xfer_us, 0) + " μs，等待 " + f(calls.a.wait_us, 0) + " → " +
        f(calls.b.wait_us, 0) + " μs，每 token " + f(calls.b.count, 0) + " 次。</p>"
      : "") +
    (g.load?.length ? '<p class="cost">两次运行的实际负载不同，原因见「运行状态」。</p>' : "") +
    ["a", "b"].map((s) => hardwareState(s, g.hardware[s], slow(s))).join("") +
    (names.length
      ? '<p class="explain">两次运行有 ' + names.length + " 处设置不同：" +
        esc(names.join("、")) + "。" +
        (names.length > 1
          ? "账单只说明时间花在哪，不能说明是哪一处造成的；要确认，请每次只改一处再测。"
          : "") +
        "</p>"
      : '<p class="explain">两次运行设置相同，差距来自运行间波动或机器状态。</p>') +
    "</div>"
  );
}
function overview() {
  if (payload.single) return breakdownView.render();
  const R = canScale ? reference() : parts(a),
    basis = ref ? R : parts(a),
    gap = total(b) - sum(basis),
    largest = Math.max(total(a), total(b), sum(R)),
    max = Math.ceil(largest / 5000) * 5000;
  const top = Object.keys(dims).sort(
    (x, y) =>
      Math.abs(parts(b)[y] - basis[y]) - Math.abs(parts(b)[x] - basis[x]),
  );
  const main = top[0],
    limit = Math.abs(parts(b)[main] - basis[main]);
  const records = Object.fromEntries(top.map((k) => [k, partRecord(k)]));
  $("canvas").innerHTML =
    gapBill() +
    '<div class="block"><div class="row"><h2>阶段时间分解</h2><small class="ml">ms / token / GPU</small></div><div class="legend">' +
    Object.keys(dims)
      .map(
        (k) =>
          "<button " +
          bind(records[k]) +
          ">" +
          point(dims[k], colors[k]) +
          "</button>",
      )
      .join("") +
    '</div><div class="stacks">' +
    [
      [tp(a), parts(a)],
      ...(canScale ? [["缩放参考", R]] : []),
      [tp(b), parts(b)],
    ]
      .map(
        ([name, vals], i) =>
          '<div class="stack ' +
          (i === 1 && canScale ? "reference" : "") +
          '"><b>' +
          name +
          '</b><div class="track">' +
          Object.keys(dims)
            .map(
              (k) =>
                '<button style="width:' +
                (vals[k] / max) * 100 +
                "%;--c:" +
                colors[k] +
                '" title="' +
                name +
                " · " +
                dims[k] +
                " " +
                ms(vals[k]) +
                '" aria-label="' +
                name +
                " · " +
                dims[k] +
                " " +
                ms(vals[k]) +
                '" ' +
                bind(records[k]) +
                ">" +
                (vals[k] / max > 0.21 ? f(vals[k] / 1000) : "") +
                "</button>",
            )
            .join("") +
          "</div><strong>" +
          f(sum(vals) / 1000) +
          "</strong></div>",
      )
      .join("") +
    '<div class="axis">' +
    Array.from(
      { length: 5 },
      (_, i) => "<span>" + f((i * max) / 4000, 1).replace(".0", "") + "</span>",
    ).join("") +
    "</div></div></div>" +
    '<div class="block lower"><div class="row"><h2>时间差归因</h2>' +
    pill(canScale ? ["相对 A", "相对参考"] : ["相对 A"], +ref, "basis") +
    '</div><div class="row summary"><b class="' +
    (gap > 0 ? "cost" : "good") +
    '">' +
    sm(gap) +
    "</b><span>" +
    tp(b) +
    " 每 token 比" +
    (ref ? "参考值" : tp(a)) +
    (gap > 0 ? "多用" : "少用") +
    " " +
    ms(Math.abs(gap)) +
    '</span></div><div class="diverge">' +
    top
      .map((k) => {
        const v = parts(b)[k] - basis[k];
        return (
          "<button " +
          bind(records[k]) +
          "><span>" +
          point(dims[k], colors[k]) +
          '</span><div><i class="' +
          (v > 0 ? "plus" : "minus") +
          '" style="width:' +
          (Math.abs(v) / (limit || 1)) * 48 +
          '%"></i></div><strong class="' +
          (v > 0 ? "cost" : "good") +
          '">' +
          sm(v) +
          "</strong></button>"
        );
      })
      .join("") +
    '</div><p class="explain">' +
    (ref
      ? "缩放参考：计算按卡数缩短；通信传输 ×" + f(D.comm_scale) +
        ({measured: "（按这台机器的实测）", fit: "（按这台机器实测的拟合）"}[
          D.comm_source
        ] || "（按环形通信的数据量推算，没有这台机器的实测）") +
        "；等待与空闲沿用基线。"
      : "差额 = 目标 − 基线。绿色表示用时减少，橙色表示用时增加。") +
    "</p></div>";
  handlePill("basis", (i) => {
    ref = !!i;
    drawMain();
  });
  const up = Object.keys(dims).filter((k) => parts(b)[k] > basis[k]),
    down = Object.keys(dims).filter((k) => parts(b)[k] < basis[k]);
  const list = (ks, word) =>
    ks.map((k) => dims[k]).join("和") +
    (ks.length > 1 ? "合计" : "") +
    word +
    ms(Math.abs(ks.reduce((s, k) => s + parts(b)[k] - basis[k], 0)));
  $("canvas").querySelector(".summary span").textContent = [
    down.length ? list(down, "减少 ") : "",
    up.length ? list(up, "增加 ") : "",
  ]
    .filter(Boolean)
    .join("，");
  const chart = $("canvas").querySelector(".stacks");
  chart.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-item]");
    if (!btn) return;
    const k =
      Object.keys(dims)[Array.from(btn.parentNode.children).indexOf(btn)];
    const isReference = btn.closest(".reference")
      ? true
      : btn.closest(".stack") === chart.querySelector(".stack")
        ? false
        : ref;
    if (isReference !== ref) {
      e.stopPropagation();
      ref = isReference;
      drawMain(false);
      inspect(partRecord(k));
    }
  });
  flows();
  return records.communication;
}
const rankKeys = [
    "gemm",
    "attention",
    "moe",
    "linear",
    "other",
    "memcpy",
    "overlap",
    "comm_xfer",
    "comm_wait",
    "comm_unmatched",
    "pp_xfer",
    "bubble",
    "idle",
  ],
  rankLabels = [
    "GEMM",
    "Attention",
    "MoE",
    "线性注意力",
    "其他计算",
    "复制",
    "重叠",
    "通信传输",
    "通信等待",
    "未匹配",
    "流水线传输",
    "气泡",
    "空闲",
  ];
function rankView() {
  const series = (payload.single ? [b] : [a, b]).flatMap((s) =>
    D.ranks[s].map((r) => ({ ...r, s })),
  );
  if (!series.length) return unavailable("缺少 Rank 统计。");
  const max = Math.max(...series.map((r) => sum(r.values)));
  let init;
  $("canvas").innerHTML =
    '<div class="block"><div class="row"><h2>各 Rank 时间分布</h2><small class="ml">ms / token</small></div><div class="legend">' +
    rankKeys
      .map((k, i) => i)
      .filter((i) => series.some((r) => r.values[rankKeys[i]] > 0))
      .map(
        (i) => "<span>" + point(rankLabels[i], colors[rankKeys[i]]) + "</span>",
      )
      .join("") +
    '</div><div class="rankList">' +
    series
      .map(({ s, rank, values: v }) => {
        const wait = D.ranks[s].map((r) => r.values.comm_wait),
          spread = Math.max(...wait) - Math.min(...wait);
        const r = record(
          tp(s) + " · Rank " + rank,
          "每 token · 每 GPU",
          rankKeys.map((k, i) => [rankLabels[i], ms(v[k])]),
          "本次运行各 Rank 平均等待的极差为 " +
            f(spread, 1) +
            " μs。点击代表步时间轴核查通信前后的活动分布。",
          { value: f(v.comm_wait, 1) + " μs 等待", jump: 1, rank, s },
        );
        if (s === b && v.comm_wait === Math.max(...wait)) init = r;
        return (
          "<button " +
          bind(r) +
          "><strong>" +
          tp(s) +
          " / R" +
          rank +
          '</strong><span class="track">' +
          rankKeys
            .map(
              (k) =>
                '<i style="width:' +
                (v[k] / max) * 100 +
                "%;background:" +
                (colors[k] || "#7fd4e1") +
                '" title="' +
                k +
                " " +
                f(v[k], 1) +
                ' μs"></i>',
            )
            .join("") +
          "</span><b>" +
          f(sum(v) / 1000) +
          "</b></button>"
        );
      })
      .join("") +
    '</div><div class="block"><h2>各 Rank 通信等待</h2><div class="waitGrid">' +
    series
      .map(
        ({ s, rank, values: v }, i) =>
          "<button " +
          bind(evidence[i]) +
          "><small>" +
          tp(s) +
          " / R" +
          rank +
          "</small><strong>" +
          f(v.comm_wait, 1) +
          ' μs</strong><div style="width:' +
          (v.comm_wait /
            Math.max(0.001, ...series.map((x) => x.values.comm_wait))) *
            100 +
          '%"></div></button>',
      )
      .join("") +
    "</div></div>";
  return init;
}
const layerKeys = ["exposed_comm_us", "compute_us", "idle_us", "total_us"],
  layerNames = ["暴露通信", "计算", "空闲", "总耗时"];
function layerView() {
  const layers = D.layers.filter((l) => l.a && l.b);
  if (!layers.length) return unavailable("没有两侧均可匹配的层。");
  const delta = (l) => l[b][metric] - l[a][metric],
    max = Math.max(...layers.map((l) => Math.abs(delta(l)))) || 1;
  const best = layers.findIndex((l) => Math.abs(delta(l)) === max);
  const zero = layers.every((l) => delta(l) >= 0)
    ? 95
    : layers.every((l) => delta(l) <= 0)
      ? 5
      : 50;
  const rs = layers.map((l, i) =>
    record(
      "Decoder · " + l.label,
      layerNames[layerKeys.indexOf(metric)] + " · 每 token 平均",
      [
        [tp(a), f(l[a][metric]) + " μs"],
        [tp(b), f(l[b][metric]) + " μs"],
        ...layerKeys.map((k, j) => [
          layerNames[j] + " Δ",
          sign(l[b][k] - l[a][k]) + " μs",
        ]),
      ],
      "本层按逻辑层号配对。层均值来自完整采集轮，不能用代表步的时间选区替代。",
      {
        pos: i,
        value: sign(delta(l)) + " μs",
        tint: delta(l) > 0 ? "var(--amber)" : "var(--mint)",
      },
    ),
  );
  $("canvas").innerHTML =
    '<div class="block"><div class="row"><h2>' +
    layers.length +
    " 层耗时变化 · 未配对 " +
    (D.layers.length - layers.length) +
    ' 层</h2><small class="ml">' +
    tp(b) +
    " − " +
    tp(a) +
    ' · μs</small></div><div class="row tools">' +
    pill(layerNames, layerKeys.indexOf(metric), "layerItem") +
    '<button class="quiet ml" id="peak">最大差异 ↗</button></div><div class="layerPlot">' +
    layers
      .map(
        (l, i) =>
          "<button " +
          bind(rs[i]) +
          ' aria-label="' +
          esc(l.label) +
          " " +
          rs[i].value +
          '" title="' +
          esc(l.label) +
          " · " +
          rs[i].value +
          '"><i style="height:' +
          (Math.abs(delta(l)) / max) * (zero === 50 ? 46 : 89) +
          "%;" +
          (delta(l) >= 0
            ? "bottom:" + (100 - zero) + "%;background:var(--amber)"
            : "top:" + zero + "%;background:var(--mint)") +
          '"></i>' +
          (i % Math.ceil(layers.length / 9) === 0
            ? "<small>" + esc(l.label) + "</small>"
            : "") +
          "</button>",
      )
      .join("") +
    '</div><small>零线上方用时增加，下方用时减少。左右方向键切换层。</small></div><div class="block layerBottom"><div class="row"><h2>分层明细</h2><small class="ml">μs / token</small></div><div class="tableScroll"><table><thead><tr><th>层</th><th>' +
    tp(a) +
    "</th><th>" +
    tp(b) +
    "</th><th>差值</th></tr></thead><tbody>" +
    layers
      .map(
        (l, i) =>
          '<tr tabindex="0" ' +
          bind(rs[i]) +
          "><td>" +
          esc(l.label) +
          "</td><td>" +
          f(l[a][metric]) +
          "</td><td>" +
          f(l[b][metric]) +
          '</td><td class="' +
          (delta(l) > 0 ? "cost" : "good") +
          '">' +
          sign(delta(l)) +
          "</td></tr>",
      )
      .join("") +
    "</tbody></table></div></div>";
  $("canvas")
    .querySelector(".layerPlot")
    .style.setProperty("--zero", zero + "%");
  handlePill("layerItem", (i) => {
    metric = layerKeys[i];
    drawMain();
  });
  $("peak").onclick = () => {
    if (best >= 0) selectLayer(best);
  };
  return rs[pos];
}
function selectLayer(i) {
  pos = Math.max(0, Math.min(evidence.length / 2 - 1, i));
  inspect(evidence[pos]);
  $("canvas")
    .querySelectorAll("tbody tr")
    [pos].scrollIntoView({ block: "nearest" });
}

function kernelView() {
  $("canvas").innerHTML =
    '<div class="block kernel"><div class="row"><h2>Kernel 对比</h2><small class="ml">变化较大的 Kernel · μs / token</small></div><div class="row tools"><input id="search" aria-label="搜索 Kernel" placeholder="搜索名称、类型或 Tile…" value="' +
    esc(filter) +
    '"><select id="sort"><option value="absolute">绝对差值</option><option value="delta">增加最多</option><option value="cost">目标耗时</option></select></div><div class="tableScroll"><table><thead><tr><th>Kernel</th><th>' +
    tp(a) +
    "</th><th>" +
    tp(b) +
    '</th><th>差值</th></tr></thead><tbody id="krows"></tbody></table></div></div>';
  $("sort").value = sort;
  function refresh() {
    evidence = [];
    const delta = (x) => x[b + "_us"] - x[a + "_us"],
      score = (x) =>
        sort === "cost"
          ? x[b + "_us"]
          : sort === "delta"
            ? delta(x)
            : Math.abs(delta(x));
    $("krows").innerHTML =
      D.kernels
        .filter((x) =>
          (x.name + " " + x.kind).toLowerCase().includes(filter.toLowerCase()),
        )
        .sort((x, y) => score(y) - score(x))
        .map((x) => {
          const short =
            x.name.match(/MT\d+x\d+x\d+/)?.[0] ||
            x.name.replace(/^void (vllm::)?/, "").split(/[<(]/)[0];
          const time = (s) => (x[s + "_calls"] ? f(x[s + "_us"], 1) : "—");
          const r = record(
            short,
            x.kind.toUpperCase() + " · 每 token 平均",
            [
              [tp(a) + " 耗时", time(a) + " μs"],
              [tp(b) + " 耗时", time(b) + " μs"],
              ["每 token 调用", x[a + "_calls"] + " → " + x[b + "_calls"]],
              ["归档名称", x.name],
            ],
            !x.a_calls || !x.b_calls
              ? "仅一侧有调用。此处用零计入累计时间差，不能据此推断单次调用变慢。"
              : "累计时长同时受调用次数和单次耗时影响。名称中的省略号来自归档。",
            { value: sign(delta(x)) + " μs" },
          );
          return (
            '<tr tabindex="0" ' +
            bind(r) +
            '><td title="' +
            esc(x.name) +
            '">' +
            esc(short) +
            "<small>" +
            esc(x.kind) +
            " · " +
            x[a + "_calls"] +
            " → " +
            x[b + "_calls"] +
            " 次</small></td><td>" +
            time(a) +
            "</td><td>" +
            time(b) +
            '</td><td class="' +
            (delta(x) > 0 ? "cost" : "good") +
            '">' +
            sign(delta(x), 1) +
            "</td></tr>"
          );
        })
        .join("") || '<tr><td colspan="4">没有匹配的 Kernel</td></tr>';
  }
  $("search").oninput = (e) => {
    filter = e.target.value;
    refresh();
    viewDefault = evidence[0];
    if (evidence.length) inspect(evidence[0]);
    if (!evidence.length)
      $("inspect").textContent = "没有匹配项，请修改关键词。";
  };
  $("sort").onchange = (e) => {
    sort = e.target.value;
    refresh();
    viewDefault = evidence[0];
    if (evidence.length) inspect(evidence[0]);
  };
  refresh();
  return evidence[0];
}
let windowMax = 0;
let start = 0,
  width = windowMax,
  pointer = null,
  interval = null,
  singleTrack = null,
  viewDefault = null;
function traceView() {
  if (payload.single) return traceLanes.render();
  if ((!payload.single && !D.timeline.a) || !D.timeline.b || !windowMax)
    return unavailable("缺少一侧的代表步时间轴。");
  const tracks = (payload.single ? [b] : [a, b]).flatMap((s) =>
    D.timeline[s].ranks.map((r) => ({ ...r, s })),
  );
  const labels = {
    overlap: "重叠",
    bubble: "气泡",
    pp_xfer: "流水线传输",
    compute: "计算",
    comm_xfer: "通信传输",
    comm_wait: "通信等待",
    idle: "空闲",
  };
  $("canvas").innerHTML =
    '<div class="block trace"><div class="row"><h2>代表步时间轴</h2><div class="row ml"><button id="zoomOut" aria-label="缩小">−</button><button id="zoomIn" aria-label="放大">＋</button><button id="restore">全览</button></div></div><div class="legend">' +
    Object.keys(labels)
      .map((k) => "<span>" + point(labels[k], colors[k]) + "</span>")
      .join("") +
    '</div><div class="ruler">' +
    Array.from(
      { length: 5 },
      (_, i) => "<span>" + f((start + (width * i) / 4) / 1000, 2) + "</span>",
    ).join("") +
    '</div><div id="lanes">' +
    tracks
      .map(
        (r, j) =>
          '<div class="lane"><b>' +
          tp(r.s) +
          " / R" +
          r.rank +
          '</b><div class="strip" data-lane="' +
          j +
          '">' +
          r.spans
            .map(([x, y, k], i) =>
              x >= start + width || y <= start
                ? ""
                : '<i data-slot="' +
                  i +
                  '" title="' +
                  labels[k] +
                  " · " +
                  f(x / 1000, 3) +
                  "–" +
                  f(y / 1000, 3) +
                  ' ms" style="left:' +
                  Math.max(0, ((x - start) / width) * 100) +
                  "%;width:" +
                  ((Math.min(y, start + width) - Math.max(x, start)) / width) *
                    100 +
                  "%;background:" +
                  colors[k] +
                  '"></i>',
            )
            .join("") +
          "</div></div>",
      )
      .join("") +
    '<div id="box" hidden></div></div><div class="row traceFoot"><button id="focusRange">放大选区</button><span>点击色块或跨 Rank 拖选时间段 · 单位 ms</span></div><p class="explain">灰色表示空闲，斜纹表示窗口外。时间轴按代表步分桶，各自从零开始。选中区间后，点击「查看源事件」定位 Kernel。</p></div>';
  const lanes = $("lanes"),
    strips = Array.from(lanes.querySelectorAll(".strip"));
  const clamp = (x, u, v) => Math.max(u, Math.min(v, x));
  if (payload.source_only) {
    $("canvas").querySelector("h2").textContent = "GPU 事件时间轴";
    $("canvas").querySelector(".explain").textContent =
      "每条轨道从该 Rank 首个 GPU 事件开始分桶，不能据此比较跨卡起点。点击色块查看源事件。";
  }
  function snapshot(x, y, lo, hi) {
    const ts = [Math.min(x, y), Math.max(x, y)],
      at = [Math.min(lo, hi), Math.max(lo, hi)],
      rows = [];
    for (let j = at[0]; j <= at[1]; j++) {
      const r = tracks[j],
        sums = Object.fromEntries(Object.keys(labels).map((k) => [k, 0]));
      for (const [p, q, k] of r.spans)
        sums[k] += Math.max(0, Math.min(q, ts[1]) - Math.max(p, ts[0]));
      const comm = sums.comm_wait + sums.comm_xfer + sums.pp_xfer;
      rows.push([
        tp(r.s) + " / R" + r.rank,
        sum(sums)
          ? "通信 " +
            f(comm, 1) +
            " μs · " +
            f((comm / sum(sums)) * 100, 1) +
            "%"
          : "窗口外",
      ]);
      if (lo === hi && sum(sums))
        for (const k in sums) rows.push([labels[k], f(sums[k], 1) + " μs"]);
    }
    return record(
      f(ts[0] / 1000, 3) + " – " + f(ts[1] / 1000, 3) + " ms",
      (payload.source_only ? "原始事件 · " : "代表步 · ") +
        (at[1] - at[0] + 1) +
        " 条轨道",
      rows,
      "暴露通信占比按当前选区内有效覆盖时长计算。时间重合只表明相对位置相近。",
      { range: [...ts, ...at], zoom: [start, width] },
    );
  }
  function overlay(r) {
    const box = $("box");
    if (!r) {
      box.hidden = true;
      $("focusRange").disabled = true;
      return;
    }
    const [x, y, lo, hi] = r.range,
      rect = lanes.getBoundingClientRect(),
      l = strips[lo].getBoundingClientRect(),
      h = strips[hi].getBoundingClientRect();
    box.hidden = x >= start + width || y <= start;
    Object.assign(box.style, {
      left:
        l.left - rect.left + clamp((x - start) / width, 0, 1) * l.width + "px",
      width:
        Math.max(
          2,
          ((Math.min(y, start + width) - Math.max(start, x)) / width) * l.width,
        ) + "px",
      top: l.top - rect.top + "px",
      height: h.bottom - l.top + "px",
    });
    $("focusRange").disabled = false;
  }
  const zoom = (x, w) => {
    width = clamp(w, 50, windowMax);
    start = clamp(x - width / 2, 0, windowMax - width);
    drawMain(false);
  };
  $("zoomOut").onclick = () => zoom(start + width / 2, width * 2);
  $("zoomIn").onclick = () => zoom(start + width / 2, width / 2);
  $("restore").onclick = () => {
    interval = null;
    start = 0;
    width = windowMax;
    drawMain();
  };
  $("focusRange").onclick = () => {
    if (interval)
      zoom(
        (interval.range[0] + interval.range[1]) / 2,
        (interval.range[1] - interval.range[0]) * 1.12,
      );
  };
  const time = (e) => {
    const r = strips[0].getBoundingClientRect();
    return start + clamp((e.clientX - r.left) / r.width, 0, 1) * width;
  };
  const track = (e) =>
    strips.reduce(
      (best, s, i) =>
        Math.abs(
          e.clientY - s.getBoundingClientRect().top - s.offsetHeight / 2,
        ) <
        Math.abs(
          e.clientY -
            strips[best].getBoundingClientRect().top -
            strips[best].offsetHeight / 2,
        )
          ? i
          : best,
      0,
    );
  lanes.onpointerdown = (e) => {
    const el = e.target.closest(".strip");
    if (!el) return;
    pointer = { x: time(e), i: +el.dataset.lane, slot: e.target.dataset.slot };
    lanes.setPointerCapture(e.pointerId);
  };
  lanes.onpointermove = (e) => {
    if (pointer) overlay(snapshot(pointer.x, time(e), pointer.i, track(e)));
  };
  lanes.onpointercancel = () => {
    pointer = null;
    overlay(interval);
  };
  lanes.onpointerup = (e) => {
    if (!pointer) return;
    const { x, i, slot } = pointer;
    pointer = null;
    if (Math.abs(x - time(e)) < width * 0.005 && i === track(e)) {
      if (slot == null) {
        overlay(interval);
        return;
      }
      const [u, v] = tracks[i].spans[+slot];
      interval = snapshot(u, v, i, i);
    } else interval = snapshot(x, time(e), i, track(e));
    overlay(interval);
    inspect(interval);
  };
  trackWatch = new ResizeObserver(() => overlay(interval));
  trackWatch.observe(lanes);
  cursorLine();
  singleTrack = (i, event) =>
    snapshot(
      event?.[0] ?? 0,
      event?.[1] ?? D.timeline[tracks[i].s].window_us,
      i,
      i,
    );
  overlay(interval);
  const all = snapshot(0, windowMax, 0, tracks.length - 1);
  return interval || all;
}
// Numbers are fixed; the order on the page is not.
const tabButtons = Array.from($("tabs").children).sort(
  (x, y) => x.dataset.tab - y.dataset.tab,
);
function drawMain(reset = true) {
  $("details").textContent = tab === 6 ? "事件关系" : "详情";
  evidence = [];
  tabButtons.forEach((el, i) => el.setAttribute("aria-pressed", tab === i));
  // Only reached from one event, so it is no entry of its own.
  $("gapTab").hidden = tab !== 8;
  // The benchmark has no phases. The box keeps its place, so nothing jumps.
  $("phase").style.visibility = tab === 9 ? "hidden" : "";
  if (trackWatch) trackWatch.disconnect();
  if (graphWatch) graphWatch.disconnect();
  if (tab === 6) {
    $("status").textContent = payload.source_only
      ? "起点相对该 Rank 首个 GPU 事件 · ← → 切换同流事件"
      : "起点相对代表步计算 · 耗时条按本页最长事件缩放 · ← → 切换同流事件 · Esc 返回";
    eventBrowser.render();
    return;
  }
  if (tab === 8) {
    kernelGap.render();
    return;
  }
  if (tab === 9) {
    const shown = runtimeView.render(payload.runtime, payload.comparison.gap?.load);
    $("notes").setAttribute("aria-pressed", false);
    $("details").setAttribute("aria-pressed", true);
    $("findings").hidden = true;
    $("inspect").hidden = false;
    $("inspect").innerHTML = shown.side;
    $("status").textContent =
      "计时轮 " + shown.seconds + " s · 鼠标放在曲线上读同一时刻的数值，放在表格行上只看那张卡";
    return;
  }
  if (tab === 7) {
    criticalView.render(reset);
    return;
  }
  const r = [overview, traceView, rankView, layerView, kernelView, peerView][
    tab
  ]();
  $("status").textContent = payload.source_only
    ? "原始事件 · 各 Rank 独立归零"
    : payload.single
      ? "单次分析 · " + (D.steps?.b ?? 1) + " 个采集步 · 代表步使用原始时长"
      : tab === 1
        ? "分桶时间轴 · 两组独立采样"
        : "采集步数 A " +
          D.steps.a +
          " / B " +
          D.steps.b +
          "　·　阶段为每 token 每卡平均，代表步按原始时长显示。";
  viewDefault = r;
  if (reset && r) inspect(r);
  if (reset && !r) {
    chosen = null;
    $("inspect").textContent = "暂无匹配数据";
  }
  mark();
}
function openTab(i) {
  tab = i;
  drawMain();
  $("canvas").scrollTop = 0;
}
tabButtons.forEach((el, i) => (el.onclick = () => openTab(i)));
$("canvas").onclick = (e) => {
  const btn = e.target.closest("[data-item]");
  if (!btn) return;
  const r = evidence[+btn.dataset.item];
  if (tab === 3) selectLayer(r.pos);
  else inspect(r);
};
$("canvas").onkeydown = (e) => {
  const item = e.target.closest("[data-item]");
  if (!item) return;
  if (e.key === "Enter" && item.tagName === "TR") {
    item.click();
    return;
  }
  if (tab === 3 && ["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    selectLayer(
      evidence[+item.dataset.item].pos + (e.key === "ArrowRight" ? 1 : -1),
    );
    $("canvas")
      .querySelectorAll(".layerPlot button")
      [pos].focus({ preventScroll: true });
  }
};
function showDetails() {
  $("notes").setAttribute("aria-pressed", false);
  $("details").setAttribute("aria-pressed", true);
  $("findings").hidden = true;
  $("inspect").hidden = false;
  const prev = chosen;
  drawMain();
  if (
    prev &&
    prev.tab === tab &&
    prev.a === a &&
    prev.ref === ref &&
    prev.metric === metric &&
    evidence.some((r) => keyOf(r) === keyOf(prev))
  )
    inspect(prev);
}
// What the agent gets of one finding.
const plainEvidence = (r) => ({
  phase: r.phase,
  title: r.title,
  sub: r.sub,
  value: r.value,
  rows: r.rows,
  body: r.body,
  side: r.s,
  rank: r.rank,
  eventID: r.eventID,
  range: r.range,
  ...(r.pathState ? { trial: { scope: r.pathState.scope, reduction_pct: r.pathState.reduce } } : {}),
});
// The page context of the agent is cut at 20000 characters.
const EVIDENCE_CHARS = 15000;
function askAgent(r) {
  if (!refs.some((x) => keyOf(x) === keyOf(r) && x.title === r.title)) {
    refs.push(r);
    while (refs.length > 1 && JSON.stringify(refs.map(plainEvidence)).length > EVIDENCE_CHARS) refs.shift();
  }
  window.vapAgentAsk?.();
}
window.vapEvidence = {
  list: () => refs.map((r) => ({ phase: r.phase, title: r.title })),
  open: (i) => refs[i] && restore(refs[i]),
  remove(i) {
    refs.splice(i, 1);
    window.vapAgentEvidence?.();
  },
};
function restore(r) {
  if ($("phase").value !== r.phase) {
    $("phase").value = r.phase;
    changePhase();
  }
  if (r.diagnostic) {
    showDetails();
    eventBrowser.open(r);
    return;
  }
  peerSide = r.peerSide;
  peerIdx = r.peerIdx;
  a = r.a;
  b = r.b;
  tab = r.tab;
  ref = r.ref;
  metric = r.metric;
  pos = r.pos;
  if (r.range) {
    interval = r;
    [start, width] = r.zoom;
  }
  if (r.eventState) eventBrowser.restore(r.eventState);
  if (r.pathState) criticalView.restore(r.pathState);
  if (r.gapState) kernelGap.restore(r.gapState);
  if (tab === 4) filter = "";
  drawKPIs();
  showDetails();
  inspect(r);
  const el = $("canvas").querySelector("tr.picked");
  if (el) el.scrollIntoView({ block: "nearest" });
}
$("details").onclick = showDetails;
let graphWatch, trackWatch;
function flows() {
  if (graphWatch) graphWatch.disconnect();
  const s = document.querySelector(".stacks");
  if (!s) return;
  const bars = [...s.querySelectorAll(".track")],
    links = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  links.classList.add("tracksLink");
  s.appendChild(links);
  const render = () => {
    const z = s.getBoundingClientRect();
    links.setAttribute("width", z.width);
    links.setAttribute("height", z.height);
    let paths = "";
    for (let i = 0; i < bars.length - 1; i++)
      for (let j = 0; j < Object.keys(dims).length; j++) {
        const p = bars[i].children[j].getBoundingClientRect(),
          q = bars[i + 1].children[j].getBoundingClientRect(),
          x = p.left - z.left,
          y = p.bottom - z.top,
          v = q.left - z.left,
          w = q.top - z.top,
          m = (y + w) / 2;
        paths +=
          '<path data-j="' +
          j +
          '" fill="' +
          Object.values(colors)[j] +
          '" opacity=".17" d="M' +
          x +
          " " +
          y +
          " C" +
          x +
          " " +
          m +
          " " +
          v +
          " " +
          m +
          " " +
          v +
          " " +
          w +
          "h" +
          q.width +
          " C" +
          (v + q.width) +
          " " +
          m +
          " " +
          (x + p.width) +
          " " +
          m +
          " " +
          (x + p.width) +
          " " +
          y +
          'Z"/>';
      }
    links.innerHTML = paths;
  };
  graphWatch = new ResizeObserver(render);
  graphWatch.observe(s);
  render();
  bars.forEach((bar) =>
    [...bar.children].forEach((el, j) => {
      const light = (on) => {
        bars.forEach((t) => t.children[j].classList.toggle("lit", on));
        links
          .querySelectorAll('[data-j="' + j + '"]')
          .forEach((x) => x.setAttribute("opacity", on ? 0.53 : 0.17));
      };
      el.onpointerenter = () => light(true);
      el.onpointerleave = () => light(false);
    }),
  );
}
function cursorLine() {
  const lanes = $("lanes"),
    l = lanes.querySelector(".strip"),
    cur = document.createElement("div");
  cur.className = "crosshair";
  cur.hidden = true;
  cur.innerHTML = "<span></span>";
  lanes.appendChild(cur);
  lanes.addEventListener("pointermove", (e) => {
    const r = l.getBoundingClientRect(),
      x = e.clientX - r.left;
    cur.hidden = x < 0 || x > r.width;
    cur.style.left = e.clientX - lanes.getBoundingClientRect().left + "px";
    cur.firstChild.style.left = x > r.width - 85 ? "-80px" : "4px";
    cur.firstChild.textContent =
      f((start + (width * x) / r.width) / 1000, 3) + " ms";
  });
  lanes.onpointerleave = () => (cur.hidden = true);
}
let payload,
  D,
  canScale = false,
  peerSide = "b",
  peerIdx = 0,
  requestID = 0;
const unavailable = (text) => {
  $("canvas").innerHTML = '<div class="block">' + esc(text) + "</div>";
  return record("数据不足", $("phase").value, [], text);
};
function peerView() {
  const ts = D.timeline[peerSide],
    list = ts?.peers || [];
  peerIdx = Math.min(Math.max(0, peerIdx), Math.max(0, list.length - 1));
  const p = list[peerIdx];
  $("canvas").innerHTML =
    '<div class="block"><div class="row"><h2>跨 Rank 通信</h2>' +
    (payload.single
      ? ""
      : pill([tp("a"), tp("b")], peerSide === "b" ? 1 : 0, "source")) +
    '</div><div id="peerRows"></div></div>';
  if (!payload.single)
    handlePill("source", (i) => {
      peerSide = i ? "b" : "a";
      peerIdx = 0;
      drawMain();
    });
  if (!p) {
    $("peerRows").textContent = "没有完整匹配的通信。";
    return record(
      "没有可关联的通信",
      tp(peerSide),
      [],
      "该代表步没有完整匹配的跨 Rank 操作。请检查参与组、采集与阶段。",
    );
  }
  const max = Math.max(...p.members.map((m) => m.duration_us), 0.001);
  const run = payload.comparison[peerSide].run;
  const source = payload.clock_sources?.[peerSide] ?? "未知";
  const rows = p.members.map((m) =>
    record(
      "R" + m.rank + " · " + p.op + " #" + p.ordinal,
      run + " · " + $("phase").value + " · 代表步 " + (ts.sample_index + 1),
      [
        ["同组 Rank", p.members.map((r) => r.rank).join(", ")],
        ["Stream", m.stream ?? "—"],
        ["Correlation", m.correlation ?? "—"],
        ["相对起点", f(m.start_us, 3) + " μs"],
        ["耗时", f(m.duration_us, 3) + " μs"],
        ["同流前序", m.previous || "未记录"],
        ["前序间隔", m.gap_us == null ? "—" : f(m.gap_us, 3) + " μs"],
        ["通信 Kernel", m.kernel],
      ],
      "耗时减去组内最短耗时，作为等待估计。最长等待不能确定责任 Rank。",
      {
        value: f(m.excess_us, 2) + " μs 超额",
        peerSide,
        peerIdx,
        member: m.rank,
        eventID: m.event_id,
        s: peerSide,
        rank: m.rank,
        jump: 1,
        eventWindow: [m.start_us, m.start_us + m.duration_us],
      },
    ),
  );
  $("peerRows").innerHTML =
    '<div class="row tools"><select id="operation" aria-label="匹配的通信">' +
    list
      .map(
        (e, i) =>
          '<option value="' +
          i +
          '">' +
          esc(
            e.dim.toUpperCase() +
              " · " +
              e.op +
              " #" +
              e.ordinal +
              " · R" +
              e.members.map((m) => m.rank).join("/") +
              " · Δ " +
              f(e.max_excess_us, 2) +
              " μs",
          ) +
          "</option>",
      )
      .join("") +
    '</select><button id="nextPeer" title="下一个匹配项">下一项 N</button></div><p>代表步匹配 ' +
    ts.matched_total +
    " 项，按最大时长差展示前 " +
    list.length +
    " 项。" +
    (p.match === "group" ? "已记录通信组" : "按拓扑推断通信组") +
    '，按组内序号与操作匹配。</p><div class="legend"><span>' +
    point("组内最短耗时", colors.compute) +
    "</span><span>" +
    point("超出部分", colors.comm_wait) +
    '</span></div><div class="rankList">' +
    p.members
      .map(
        (m, i) =>
          "<button " +
          bind(rows[i]) +
          "><strong>R" +
          m.rank +
          '</strong><span class="track"><i style="background:#75a0ff;width:' +
          (Math.max(0, m.duration_us - m.excess_us) / max) * 100 +
          '%"></i><i style="background:#ea819e;width:' +
          (m.excess_us / max) * 100 +
          '%"></i></span><b>' +
          f(m.duration_us, 2) +
          "</b></button>",
      )
      .join("") +
    "</div><p>各成员的耗时（μs），条形按左侧对齐。时钟来源 " +
    esc(source) +
    "，不按跨卡时间戳判断到达顺序。</p>";
  $("operation").value = peerIdx;
  $("operation").onchange = (e) => {
    peerIdx = Number(e.target.value);
    drawMain();
  };
  $("nextPeer").onclick = () => {
    peerIdx = (peerIdx + 1) % list.length;
    drawMain();
  };
  return rows[
    p.members.findIndex(
      (m) => m.excess_us === Math.max(...p.members.map((v) => v.excess_us)),
    )
  ];
}
function drawKPIs() {
  if (payload.single) {
    const t = D.timeline.b,
      run = payload.comparison.b,
      timed = (v, digits, unit) =>
        Number.isFinite(v) ? f(v, digits) + " " + unit : "未采集";
    const kpis = payload.source_only
      ? [
          ["Rank 数", t.ranks.length, "导入文件"],
          ["GPU 事件", payload.event_count.toLocaleString(), "所有 Rank"],
          ["最长窗口", ms(t.window_us), "每卡从首个事件至末个事件"],
          ["分析范围", "原始事件", "无步级归因"],
        ]
      : [
          ["布局", run.parallel, run.model || "模型未知"],
          ["并发", run.concurrency ?? "未记录", "基准配置"],
          [
            "输出吞吐",
            timed(run.bench.output_tok_s, 1, "tok/s"),
            "关闭 Profiler 的计时轮",
          ],
          [
            "平均 TPOT",
            timed(run.bench.tpot_ms_mean, 2, "ms"),
            "关闭 Profiler 的计时轮",
          ],
        ];
    $("kpis").innerHTML = kpis
      .map(
        ([k, v, d]) =>
          '<div title="' +
          esc(d) +
          '"><div class="row"><span>' +
          esc(k) +
          '</span></div><div class="row metric"><b>' +
          esc(v) +
          "</b></div><small>" +
          esc(d) +
          "</small></div>",
      )
      .join("");
    return;
  }
  const C = payload.comparison;
  const titles = ["输出吞吐", "平均 TPOT", "每卡吞吐", "阶段时间"];
  const metrics = [
    (s) => C[s].bench.output_tok_s,
    (s) => C[s].bench.tpot_ms_mean,
    (s) =>
      C[s].bench.output_tok_s == null
        ? NaN
        : C[s].bench.output_tok_s / C[s].gpus,
    (s) => D.round_us[s] / 1000,
  ];
  const traceOnly =
    payload.comparison_issues.length > 0 ||
    ![0, 1].some((i) => [a, b].every((s) => Number.isFinite(metrics[i](s))));
  if (traceOnly) {
    const [x, y] = [a, b].map((s) => D.round_us[s] / 1000);
    $("kpis").innerHTML =
      '<div class="phaseSummary"><span>阶段时间</span><b>A　' +
      f(x) +
      "　→　B　" +
      f(y) +
      ' ms/token/GPU</b><span class="' +
      (y > x ? "cost" : "good") +
      '">' +
      pct(x, y) +
      "</span><small>缺少可比的吞吐和延迟数据</small></div>";
    return;
  }
  $("kpis").innerHTML = metrics
    .map((fn, i) => {
      const x = fn(a),
        y = fn(b),
        ok =
          Number.isFinite(x) &&
          Number.isFinite(y) &&
          (i === 3 || !payload.comparison_issues.length);
      const u = ["tok/s", "ms", "tok/s/GPU", "ms/token/GPU"][i];
      return (
        '<div><div class="row"><span>' +
        titles[i] +
        '</span><small class="ml">' +
        (i === 3 ? "采集" : "计时") +
        '</small></div><div class="row metric"><b>' +
        (ok ? f(y) : "—") +
        "</b>" +
        (ok
          ? '<em class="' +
            ((y - x) * [1, -1, 1, -1][i] >= 0 ? "good" : "cost") +
            '">' +
            pct(x, y) +
            "</em>"
          : "") +
        "</div><small>" +
        (ok ? "A　" + f(x) + " " + u : "缺失或不可比") +
        "</small></div>"
      );
    })
    .join("");
}
function phaseSummary(header) {
  const c = header?.phase_coverage;
  if (!c?.ranges) return "";
  if (c.status === "unknown") return "未识别到阶段标记";
  const counts = ["prefill", "decode", "mixed"].map((k) => {
    const [lo, hi] = c.ranges[k];
    return k[0].toUpperCase() + k.slice(1) + " " + (lo === hi ? lo : lo + "–" + hi);
  });
  const warning = {miss: "未命中目标", partial: "仅部分 Rank 命中"}[c.status];
  return "每 Rank 原始步数　" + counts.join("　") +
    (warning ? " · " + warning + " " + c.mode : "");
}
function changePhase() {
  eventBrowser.reset();
  const C = payload.comparison;
  D = C.phases[$("phase").value];
  const seq = D.sequences_per_step;
  canScale =
    !payload.single &&
    !payload.comparison_issues.length &&
    C.mode === "scaling" &&
    D.comm_scale != null &&
    seq.a > 0 &&
    seq.a === seq.b &&
    [a, b].every(
      (s) =>
        C[s].gpus === C[s].topology.tp &&
        ["pp", "dp", "ep"].every((k) => (C[s].topology[k] ?? 1) === 1),
    );
  ref = false;
  pos = 0;
  filter = "";
  interval = null;
  pointer = null;
  start = 0;
  chosen = null;
  peerIdx = 0;
  peerSide = "b";
  windowMax = width = Math.max(
    0,
    ...Object.values(D.timeline).map((t) => t?.window_us || 0),
  );
  const timeline = D.timeline.b;
  const single = payload.single;
  const tabs = tabButtons;
  tabs.forEach((el, i) => {
    el.hidden = single && ![0, 1, 2, 5, 6, 7, 8].includes(i);
  });
  tabs[9].hidden = !runtimeView.has(payload.runtime);
  $("result").classList.toggle("oneRun", single);
  tabs[0].textContent = single ? "时间拆解" : "时间归因";
  tabs[1].textContent = single ? "时间轴" : "时间轴对照";
  if (single) {
    tabs[0].hidden = !D.breakdown;
    tabs[1].hidden = !timeline?.ranks?.some((r) => r.spans?.length);
    tabs[2].hidden = (D.ranks?.b?.length ?? 0) < 2;
    tabs[5].hidden = !timeline?.peers?.length;
    tabs[7].hidden = !timeline?.critical?.nodes?.length;
    if (tab === 8 || tabs[tab].hidden)
      tab = !tabs[0].hidden ? 0 : !tabs[1].hidden ? 1 : !tabs[7].hidden ? 7 : !tabs[2].hidden ? 2 : 6;
    const coverage = C.b.phase_coverage;
    const missing = Object.entries(coverage?.ranges || {})
      .filter(([phase, [, hi]]) => hi && !C.phases[phase])
      .map(([phase]) => phase);
    $("message").textContent = [
      payload.notice,
      phaseSummary(C.b),
      missing.length && missing.join(" / ") + " 有标记，缺少可归因的完整步骤",
    ].filter(Boolean).join(" · ");
  } else {
    $("message").textContent =
      payload.notice ||
      (payload.comparison_issues.length
        ? "仅展示采集差异，计时不可比 · " +
          payload.comparison_issues.join(" / ")
        : "A → B　" + C.a.model + "　·　并发 " + C.a.concurrency);
    if (tab === 8 || tabs[tab].hidden) tab = 0;
    if (seq.a !== seq.b)
      $("message").textContent += "　·　活跃序列不同 " + seq.a + " → " + seq.b;
    if (C.mode === "scaling" && D.comm_scale == null)
      $("message").textContent += "　·　缩放参考无法估算：缺少通信基准";
  }
  $("notes").hidden = !Object.values(D.diagnostics || {}).some((x) => x?.items);
  $("message").classList.toggle(
    "cost",
    !single && (!!payload.comparison_issues.length || seq.a !== seq.b),
  );
  kernelGap.reset();
  criticalView.reset();
  signals.reset();
  breakdownView.reset();
  traceLanes.reset();
  drawKPIs();
  openTab(tab);
}
async function loadJSON(url, body) {
  const res = await fetch(
    url,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!res.headers.get("content-type")?.includes("application/json"))
    throw Error("HTTP " + res.status + " · 请从已登录的 VAP 服务进入");
  const data = await res.json();
  if (!res.ok) throw Error(data.message || "请求失败 " + res.status);
  return data;
}
function resetResult() {
  eventBrowser.reset();
  requestID++;
  payload = null;
  D = null;
  refs = [];
  chosen = null;
  tab = 0;
  $("analyze").disabled = false;
  $("result").hidden = $("files").hidden = true;
  $("inspect").hidden = false;
  $("findings").hidden = true;
  $("details").setAttribute("aria-pressed", true);
  $("notes").setAttribute("aria-pressed", false);
  $("message").textContent = "";
  viewDefault = null;
  window.vapAgentEvidence?.();
  $("message").classList.remove("cost");
}
let runList = [],
  paired = false,
  // The user turned A and B round on purpose.
  swapped = false;
const availableRuns = () =>
  runList.filter((r) => (paired ? r.compare !== false : r.single !== false));
function configureRuns(keep = true) {
  const previous = keep ? $("target").value : "";
  const priorBase = keep ? $("base").value : "";
  const options = availableRuns();
  Array.from($("runMode").children).forEach((btn, i) => {
    btn.setAttribute("aria-pressed", paired === (i === 1));
    btn.disabled =
      i === 0
        ? !runList.some((r) => r.single !== false)
        : runList.filter((r) => r.compare !== false).length < 2;
  });
  $("analyze").textContent = paired ? "开始对比" : "开始分析";
  $("targetCaption").textContent = paired ? "目标 B" : "运行";
  $("baseField").hidden = $("swap").hidden = $("base").disabled = !paired;
  for (const key of ["target", "base"]) {
    const el = $(key);
    el.replaceChildren();
    for (const r of options) {
      if (paired && key === "target" && r.baselines?.length === 0) continue;
      el.add(
        new Option(
          [
            r.run_dir,
            r.parallel,
            r.model,
            r.concurrency != null ? "C" + r.concurrency : null,
            r.source,
          ]
            .filter(Boolean)
            .join(" · "),
          r.run_dir,
        ),
      );
    }
  }
  const choose = (key, name) => {
    if (Array.from($(key).options).some((o) => o.value === name))
      $(key).value = name;
  };
  choose("target", previous);
  choose("base", priorBase);
  ensurePair();
}
function ensurePair() {
  const target = $("target").value;
  const selected = runList.find((r) => r.run_dir === target);
  for (const option of $("base").options) {
    option.disabled =
      option.value === target ||
      Boolean(
        paired &&
          selected?.baselines &&
          !selected.baselines.includes(option.value),
      );
  }
  const possible = Array.from($("base").options).filter((o) => !o.disabled);
  if (!possible.some((o) => o.selected))
    $("base").value = possible[0]?.value || "";
  const base = runList.find((r) => r.run_dir === $("base").value);
  $("swap").disabled =
    paired && Boolean(base?.baselines && !base.baselines.includes(target));
  $("analyze").disabled = !target || (paired && !possible.length);
  $("message").textContent = !target
    ? "没有可用的 Rank Trace。"
    : paired && !possible.length
      ? "没有可供对比的基线。"
      : "";
}
handlePill("runMode", (i) => {
  if (paired === (i === 1)) return;
  paired = i === 1;
  resetResult();
  configureRuns();
});
async function loadRuns(initial = false) {
  resetResult();
  const id = requestID;
  $("message").textContent = "正在读取运行…";
  $("analyze").disabled = true;
  runList = [];
  for (const el of $("runMode").children) el.disabled = true;
  try {
    const data = await loadJSON("/api/analysis/runs");
    if (id !== requestID) return;
    runList = data.runs.filter((r) => r.rank_traces > 0);
    const preset =
      initial &&
      data.initial?.[
        new URLSearchParams(location.search).get("mode") || "default"
      ];
    if (preset) paired = Boolean(preset.base);
    if (runList.length && !runList.some((r) => r.single !== false))
      paired = true;
    else if (runList.filter((r) => r.compare !== false).length < 2)
      paired = false;
    configureRuns();
    if (preset && availableRuns().some((r) => r.run_dir === preset.target)) {
      $("target").value = preset.target;
      ensurePair();
      if (
        paired &&
        Array.from($("base").options).some(
          (o) => o.value === preset.base && !o.disabled,
        )
      )
        $("base").value = preset.base;
      if (!$("analyze").disabled) $("selectRuns").requestSubmit();
    }
    if (id !== requestID) return;
    if (!runList.length) $("message").textContent = "";
    runBoard.show();
  } catch (err) {
    if (id === requestID) $("message").textContent = err.message;
  }
}
$("selectRuns").onsubmit = async (e) => {
  e.preventDefault();
  runOptions.open = false;
  resetResult();
  if (paired && !swapped) {
    // Scaling only reads correctly from fewer cards to more.
    const cards = (id) =>
      runList.find((x) => x.run_dir === $(id).value)?.gpus || 0;
    if (cards("target") && cards("base") > cards("target")) {
      [$("base").value, $("target").value] = [$("target").value, $("base").value];
      ensurePair();
    }
  }
  const id = requestID,
    body = {
      ...(paired
        ? { base_run: $("base").value, target_run: $("target").value }
        : { run_dir: $("target").value }),
      workspace: true,
      refresh: $("refresh").checked,
    };
  if ($("depth").value) body.num_layers = Number($("depth").value);
  if (paired && body.base_run === body.target_run) {
    $("message").textContent = "请选择不同的运行";
    return;
  }
  runBoard.hide();
  $("message").textContent = "正在解析 Trace，首次分析可能需要一些时间…";
  $("analyze").disabled = true;
  try {
    const result = await loadJSON(
      paired ? "/api/analysis/compare" : "/api/analysis/layers",
      body,
    );
    if (id !== requestID) return;
    payload = result;
    const names = Object.keys(result.comparison.phases);
    $("downloads").replaceChildren();
    for (const d of result.downloads) {
      const a = document.createElement("a");
      a.href = d.download_url;
      a.textContent = d.label;
      $("downloads").append(a);
    }
    $("files").hidden = !result.downloads.length;
    if (!names.length) {
      $("message").textContent = [
        paired ? "未找到共有阶段。" : "没有可归因的完整步骤，请延长采集窗口。",
        paired && phaseSummary(result.comparison.a),
        phaseSummary(result.comparison.b),
      ].filter(Boolean).join(" · ");
      return;
    }
    $("phase").replaceChildren(...names.map((n) => {
      const steps = result.comparison.phases[n].steps?.b;
      const label = n === "source" ? "整段采集" : n[0].toUpperCase() + n.slice(1);
      return new Option(!paired && steps ? label + " · " + steps + " 步" : label, n);
    }));
    $("phase").title = "仅显示有完整步骤可归因的阶段，对比时取两次运行的交集";
    const target = !paired && result.comparison.b.phase_coverage?.mode;
    $("phase").value = names.includes(target) ? target :
      target === "prefill" && names.includes("mixed") ? "mixed" :
      names.includes("decode") ? "decode" : names[0];
    $("result").hidden = false;
    if (new URLSearchParams(location.search).get("view") === "gap") tab = 8;
    changePhase();
  } catch (err) {
    if (id === requestID) {
      $("result").hidden = true;
      $("message").textContent = err.message;
    }
  } finally {
    if (id === requestID) $("analyze").disabled = false;
  }
};
$("phase").onchange = changePhase;
const runOptions = $("runOptions");
document.addEventListener("click", (e) => {
  if (!runOptions.contains(e.target)) runOptions.open = false;
});
runOptions.onkeydown = (e) => {
  if (e.key === "Escape") {
    runOptions.open = false;
    runOptions.querySelector("summary").focus();
  }
};
$("depth").oninvalid = () => {
  runOptions.open = true;
};
$("reload").onclick = () => loadRuns();
for (const k of ["base", "target"])
  $(k).onchange = () => {
    resetResult();
    ensurePair();
  };
$("swap").onclick = () => {
  const x = $("base").value;
  $("base").value = $("target").value;
  $("target").value = x;
  resetResult();
  ensurePair();
};
$("guide").onclick = () => $("help").showModal();
$("notes").onclick = () => {
  $("inspect").hidden = true;
  $("findings").hidden = false;
  for (const k of ["notes", "details"])
    $(k).setAttribute("aria-pressed", k === "notes");
};
document.addEventListener("keydown", (e) => {
  if (
    !e.ctrlKey &&
    !e.metaKey &&
    !e.altKey &&
    !e.target.matches("input,select,textarea") &&
    !$("help").open &&
    !$("importer").open &&
    !$("pair").hidden &&
    D &&
    tab === 5 &&
    e.key.toLowerCase() === "n"
  )
    $("nextPeer")?.click();
});
async function analyzeRun(id, refresh = true, base = null) {
  if (refresh) await loadRuns();
  const usable = (name, kind) =>
    runList.some((r) => r.run_dir === name && r[kind] !== false);
  if (base ? !usable(id, "compare") || !usable(base, "compare") : !usable(id, "single"))
    throw Error("找不到该运行的 Trace，请刷新列表或检查采集结果。");
  paired = Boolean(base);
  $("depth").value = "";
  configureRuns(false);
  $("target").value = id;
  ensurePair();
  if (base) $("base").value = base;
  history.replaceState(null, "", "?run=" + encodeURIComponent(id) + (base ? "&base=" + encodeURIComponent(base) : ""));
  $("selectRuns").requestSubmit();
}
{
  let upload = null;
  $("importPick").onclick = () => {
    if ($("importLayers").reportValidity()) $("importFile").click();
  };
  $("importClose").onclick = () => $("importer").close();
  $("importer").onclose = () => upload?.abort();
  $("importFile").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    if (!file.size || file.size > 2 * 1024 ** 3)
      return ($("importSay").textContent = "请选择非空文件，最大 2 GiB。");
    upload = new AbortController();
    $("importPick").disabled = true;
    $("importSay").textContent = "正在上传并检查…";
    try {
      const query = new URLSearchParams({ name: file.name, layers: $("importLayers").value || "0" });
      const res = await fetch("/api/library/import?" + query, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
        signal: upload.signal,
      });
      const reply = await res.json();
      if (!res.ok) throw Error(reply.message);
      $("importer").close();
      await analyzeRun(reply.run);
    } catch (err) {
      if (err.name !== "AbortError") $("importSay").textContent = "没有导入：" + err.message;
    } finally {
      upload = null;
      $("importPick").disabled = false;
    }
  };
}
// The list of runs, and what is open right now.
const runBoard = (() => {
  let ticked = [];
  const find = (id) => runList.find((r) => r.run_dir === id);
  const parts = (id) => {
    const m = id.match(/^\d{4}(\d\d)(\d\d)_(\d\d)(\d\d)\d\d_(?:[0-9a-f]{8}_)?(.+)$/);
    return m ? { name: m[5], time: `${m[1]}-${m[2]} ${m[3]}:${m[4]}` } : { name: id, time: "" };
  };
  const when = (r) => parts(r.run_dir).time || new Date(r.updated * 1000).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
  const sortKey = (r) =>
    /^\d{8}_\d{6}/.test(r.run_dir) ? r.run_dir : new Date(r.updated * 1000).toISOString().replace(/[-:]/g, "").replace("T", "_");
  const model = (r) => (r.model || r.source || "").split("/").pop();
  const number = (x, digits) => (Number.isFinite(x) ? x.toFixed(digits) : "—");

  function draw() {
    const query = $("runFind").value.trim().toLowerCase();
    const rows = runList.filter((r) => `${r.run_dir} ${r.model} ${r.parallel}`.toLowerCase().includes(query));
    rows.sort((a, b) => sortKey(b).localeCompare(sortKey(a)));
    // Speeds of different models say nothing about each other.
    const most = (r) => Math.max(...runList.filter((x) => x.model === r.model).map((x) => x.output_tok_s || 0));
    $("runRows").innerHTML = rows.map((r) => {
      const { name } = parts(r.run_dir);
      return `<tr data-run="${esc(r.run_dir)}" title="${esc(r.run_dir)}" class="${ticked.includes(r.run_dir) ? "ticked" : ""}"><td>${
        r.compare === false ? "" : `<input type="checkbox" ${ticked.includes(r.run_dir) ? "checked" : ""} aria-label="对比 ${esc(name)}" />`
      }</td><td><button type="button" ${r.single === false ? "disabled" : ""}>${esc(name)}</button></td><td>${esc(model(r))}</td><td>${r.parallel ? `<em>${esc(r.parallel)}</em>` : "—"}</td><td>${r.concurrency ?? "—"}</td><td class="bar"><i style="width:${r.output_tok_s ? (100 * r.output_tok_s) / most(r) : 0}%"></i><b>${number(r.output_tok_s, 0)}</b></td><td>${number(r.tpot_ms, 1)}</td><td>${esc(when(r))}</td></tr>`;
    }).join("") || `<tr><td colspan="8">${runList.length ? "没有匹配的运行" : "还没有带 Trace 的运行。可以导入一份，或在环境配置里打开采集后跑一次。"}</td></tr>`;
    const pair = $("runPair");
    pair.hidden = ticked.length !== 2;
    if (!pair.hidden) pair.textContent = "对比选中的两次";
    $("runHint").textContent = ticked.length === 1
      ? `已选 ${parts(ticked[0]).name}，再勾一个来对比`
      : "点一行直接打开，勾选两行可以对比";
  }
  // A is the smaller or earlier run, so B reads as the change.
  function order(ids) {
    const [a, b] = ids.map(find).sort((x, y) => (x.gpus || 0) - (y.gpus || 0) || x.run_dir.localeCompare(y.run_dir));
    return b.baselines && !b.baselines.includes(a.run_dir) ? [b, a] : [a, b];
  }
  function show(keep = []) {
    ticked = keep.filter((id) => find(id)?.compare !== false);
    $("runBoard").hidden = false;
    $("nowRun").hidden = true;
    $("selectRuns").classList.remove("opened");
    draw();
  }
  function hide() {
    $("runBoard").hidden = true;
    const chip = (id, side) => {
      const r = find(id), { name } = parts(id);
      return `<span class="runChip" title="${esc(id)}">${side ? `<u>${side}</u>` : ""}<b>${esc(name)}</b>${[r?.parallel, r?.concurrency != null && "并发 " + r.concurrency, model(r || {})].filter(Boolean).map((x) => `<small>${esc(x)}</small>`).join("")}</span>`;
    };
    $("nowRun").innerHTML = `<button type="button" id="backRuns">‹ 全部运行</button>${
      paired
        ? chip($("base").value, "A") + `<button type="button" id="swapRuns" title="交换 A 和 B" aria-label="交换 A 和 B">⇄</button>` + chip($("target").value, "B")
        : chip($("target").value) + `<a href="/api/profile/archive?run_dir=${encodeURIComponent($("target").value)}">下载 Trace</a>` + (find($("target").value)?.compare === false ? "" : '<button type="button" id="pickSecond">＋ 对比另一次</button>')
    }`;
    $("nowRun").hidden = false;
    $("selectRuns").classList.add("opened");
  }
  function back(keep) {
    resetResult();
    history.replaceState(null, "", location.pathname);
    show(keep);
  }
  const start = (id, base) =>
    analyzeRun(id, false, base).catch((err) => ($("message").textContent = err.message));
  $("runRows").onclick = (e) => {
    const row = e.target.closest("[data-run]");
    if (!row) return;
    const id = row.dataset.run;
    if (e.target.closest("td") === row.cells[0]) {
      if (find(id).compare === false) return;
      ticked = ticked.includes(id) ? ticked.filter((x) => x !== id) : [...ticked, id].slice(-2);
      return draw();
    }
    if (find(id).single !== false) start(id);
  };
  $("runFind").oninput = draw;
  $("runImport").onclick = () => {
    $("importSay").textContent = "";
    $("importer").showModal();
  };
  $("runPair").onclick = () => {
    const [a, b] = order(ticked);
    start(b.run_dir, a.run_dir);
  };
  $("nowRun").onclick = (e) => {
    const id = e.target.closest("button")?.id;
    if (id === "backRuns") back([]);
    if (id === "pickSecond") back([$("target").value]);
    if (id === "swapRuns") {
      swapped = !swapped;
      start($("base").value, $("target").value);
    }
  };
  return { show, hide };
})();
document.addEventListener("DOMContentLoaded", async () => {
  await loadRuns(true);
  const query = new URLSearchParams(location.search);
  if (query.has("run"))
    analyzeRun(query.get("run"), false, query.get("base")).catch((err) => ($("message").textContent = err.message));
});
window.vapPage = () => ({
  page: "Trace 分析",
  run: $("target").value,
  baseline: paired ? $("base").value : null,
  phase: $("phase").value,
  ...(D ? { attached_evidence: refs.map(plainEvidence), looking_at: chosen && plainEvidence(chosen) } : {}),
});
