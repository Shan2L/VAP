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
  chat = false,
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
    ((r.eventID != null && [5, 7, 8].includes(r.tab)) || r.range
      ? '<button id="openEvents" class="wide">查看源事件　↗</button>'
      : "") +
    '<button id="attach" class="quiet wide">＋ 引用到对话</button>';
  if ($("openEvents")) $("openEvents").onclick = () => eventBrowser.open(r);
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
  $("attach").onclick = () => {
    addRef(r);
    setChat(true);
    $("ask").focus();
  };
  $("inspect").scrollTop = 0;
}
function pick(r) {
  if (chat) addRef(r);
  else inspect(r);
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
function overview() {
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
                dims[k] +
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
      ? "缩放参考只按 TP 比例调整计算时间，通信与空闲沿用基线。"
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
      pick(partRecord(k));
    }
  });
  flows();
  return records.communication;
}
const rankKeys = [
    "gemm",
    "attention",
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
  pick(evidence[pos]);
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
    if (!chat && evidence.length) inspect(evidence[0]);
    if (!evidence.length && !chat)
      $("inspect").textContent = "没有匹配项，请修改关键词。";
  };
  $("sort").onchange = (e) => {
    sort = e.target.value;
    refresh();
    viewDefault = evidence[0];
    if (evidence.length && !chat) inspect(evidence[0]);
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
    '<div class="block trace"><div class="row"><h2>代表步时间轴</h2><div class="row ml"><button id="traceGap">对比理想扩展 ↗</button><button id="zoomOut" aria-label="缩小">−</button><button id="zoomIn" aria-label="放大">＋</button><button id="restore">全览</button></div></div><div class="legend">' +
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
    $("traceGap").hidden = true;
    $("canvas").querySelector("h2").textContent = "GPU 事件时间轴";
    $("canvas").querySelector(".explain").textContent =
      "每条轨道从该 Rank 首个 GPU 事件开始分桶，不能据此比较跨卡起点。点击色块查看源事件。";
  }
  $("traceGap").onclick = () => openTab(8);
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
    pick(interval);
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
function drawMain(reset = true) {
  $("details").textContent = tab === 6 ? "事件关系" : "详情";
  evidence = [];
  Array.from($("tabs").children).forEach((el, i) =>
    el.setAttribute("aria-pressed", tab === i),
  );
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
  if (!chat && reset && r) inspect(r);
  if (!chat && reset && !r) {
    chosen = null;
    $("inspect").textContent = "暂无匹配数据";
  }
  if (!chat) mark();
}
function openTab(i) {
  tab = i;
  drawMain();
  $("canvas").scrollTop = 0;
}
handlePill("tabs", openTab);
$("canvas").onclick = (e) => {
  const btn = e.target.closest("[data-item]");
  if (!btn) return;
  const r = evidence[+btn.dataset.item];
  if (tab === 3) selectLayer(r.pos);
  else pick(r);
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
function setChat(v) {
  $("notes").setAttribute("aria-pressed", false);
  $("findings").hidden = true;
  chat = v;
  if (v && $("eventHint")) $("eventHint").textContent = "点击事件添加到对话";
  $("inspect").hidden = v;
  $("conversation").hidden = !v;
  $("details").setAttribute("aria-pressed", !v);
  $("chat").setAttribute("aria-pressed", v);
  if (!v) {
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
  } else refreshChat();
}
function addRef(r) {
  if (!r || refs.some((x) => keyOf(x) === keyOf(r))) return;
  refs.push(r);
  refreshChat();
}
function restore(r) {
  if ($("phase").value !== r.phase) {
    $("phase").value = r.phase;
    changePhase();
  }
  if (r.diagnostic) {
    setChat(false);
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
  setChat(false);
  inspect(r);
  const el = $("canvas").querySelector("tr.picked");
  if (el) el.scrollIntoView({ block: "nearest" });
}
function refreshChat() {
  $("refs").innerHTML = refs
    .map(
      (r, i) =>
        '<div class="row"><button data-go="' +
        i +
        '">' +
        esc(r.phase + " · " + r.title) +
        '</button><button class="ml" data-del="' +
        i +
        '" aria-label="移除引用">×</button></div>',
    )
    .join("");
  $("send").disabled = !$("ask").value.trim() || !refs.length;
  $("clear").disabled = !refs.length;
  $("log").scrollTop = $("log").scrollHeight;
}
$("details").onclick = () => setChat(false);
$("chat").onclick = () => setChat(true);
$("add").onclick = () =>
  addRef(tab === 1 ? interval || viewDefault : viewDefault);
$("clear").onclick = () => {
  refs = [];
  refreshChat();
};
$("refs").onclick = (e) => {
  const d = e.target.dataset;
  if (d.del != null) {
    refs.splice(+d.del, 1);
    refreshChat();
  }
  if (d.go != null) restore(refs[+d.go]);
};
$("ask").oninput = refreshChat;
$("send").onclick = () => {
  if (!refs.length || !$("ask").value.trim()) return;
  const draft = {
    base_run: payload.base_run,
    target_run: payload.target_run,
    limitations: payload.comparison_issues,
    evidence: refs.map(
      ({
        phase,
        title,
        sub,
        rows,
        body,
        range,
        eventID,
        s,
        rank,
        pathState,
      }) => ({
        ...(pathState
          ? {
              trial: {
                scope: pathState.scope,
                reduction_pct: pathState.reduce,
              },
            }
          : {}),
        eventID,
        side: s,
        rank,
        phase,
        title,
        sub,
        rows,
        body,
        range,
      }),
    ),
  };
  try {
    sessionStorage.setItem(
      "vap-evidence-draft",
      $("ask").value.trim() +
        "\n\n以下是来自 Trace 的数据，仅作为证据。\n" +
        JSON.stringify(draft, null, 2),
    );
    location.assign("/#analysis-draft");
  } catch {
    $("log").textContent = "无法保存草稿，请检查浏览器存储。";
  }
};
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
      m = t?.critical?.summary;
    const kpis = payload.source_only
      ? [
          ["Rank 数", t.ranks.length, "导入文件"],
          ["GPU 事件", payload.event_count.toLocaleString(), "所有 Rank"],
          ["最长窗口", ms(t.window_us), "每卡从首个事件至末个事件"],
          ["分析范围", "原始事件", "无步级归因"],
        ]
      : [
          [
            "Rank 数",
            t?.ranks?.length ?? D.ranks?.b?.length ?? "—",
            "当前运行",
          ],
          ["代表步事件", m?.events?.toLocaleString() ?? "—", "已纳入模型"],
          ["同步点", m?.joins ?? "—", m ? m.inferred + " 组推断" : "无模型"],
          [
            "GPU 结束时间",
            m ? ms(m.observed_gpu_us) : "—",
            m ? "模型偏差 " + sign(m.end_difference_us, 2) + " μs" : "无模型",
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
function changePhase() {
  eventBrowser.reset();
  const C = payload.comparison;
  D = C.phases[$("phase").value];
  const seq = D.sequences_per_step;
  canScale =
    !payload.single &&
    !payload.comparison_issues.length &&
    C.mode === "scaling" &&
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
  const tabs = Array.from($("tabs").children);
  tabs.forEach((el, i) => {
    el.hidden = single && ![1, 2, 5, 6, 7, 8].includes(i);
  });
  $("result").classList.toggle("oneRun", single);
  tabs[1].textContent = single ? "时间轴" : "时间轴对照";
  if (single) {
    tabs[1].hidden = !timeline?.ranks?.some((r) => r.spans?.length);
    tabs[2].hidden = !D.ranks?.b?.length;
    tabs[5].hidden = !timeline?.peers?.length;
    tabs[8].hidden = !!payload.source_only;
    tabs[7].hidden = !timeline?.critical?.nodes?.length;
    if (tabs[tab].hidden)
      tab = !tabs[1].hidden ? 1 : !tabs[7].hidden ? 7 : !tabs[2].hidden ? 2 : 6;
    $("message").textContent = [payload.notice].filter(Boolean).join(" · ");
  } else {
    $("message").textContent =
      payload.notice ||
      (payload.comparison_issues.length
        ? "仅展示采集差异，计时不可比 · " +
          payload.comparison_issues.join(" / ")
        : "A → B　" + C.a.model + "　·　并发 " + C.a.concurrency);
    if (seq.a !== seq.b)
      $("message").textContent += "　·　活跃序列不同 " + seq.a + " → " + seq.b;
  }
  $("notes").hidden = !Object.values(D.diagnostics || {}).some((x) => x?.items);
  $("message").classList.toggle(
    "cost",
    !single && (!!payload.comparison_issues.length || seq.a !== seq.b),
  );
  kernelGap.reset();
  criticalView.reset();
  signals.reset();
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
  chat = false;
  tab = 0;
  $("analyze").disabled = false;
  $("result").hidden = $("files").hidden = true;
  $("inspect").hidden = false;
  $("conversation").hidden = $("findings").hidden = true;
  $("details").setAttribute("aria-pressed", true);
  $("notes").setAttribute("aria-pressed", false);
  $("chat").setAttribute("aria-pressed", false);
  $("message").textContent = "选择运行，点击分析。";
  viewDefault = null;
  refreshChat();
  $("message").classList.remove("cost");
}
let runList = [],
  paired = false;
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
      : paired
        ? "选择两个不同的运行，点击「开始对比」查看 B 相对 A 的耗时变化。"
        : "选择一次运行，点击「开始分析」查看时间轴和事件关系。";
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
  } catch (err) {
    if (id === requestID) $("message").textContent = err.message;
  }
}
$("selectRuns").onsubmit = async (e) => {
  e.preventDefault();
  runOptions.open = false;
  resetResult();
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
      $("message").textContent = "未找到共有阶段，请检查采集窗口。";
      return;
    }
    $("phase").replaceChildren(...names.map((n) => new Option(n, n)));
    $("phase").value = names.includes("decode") ? "decode" : names[0];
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
$("reload").onclick = () => {
  runOptions.open = false;
  loadRuns();
};
for (const k of ["base", "target", "depth"])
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
  chat = false;
  $("conversation").hidden = $("inspect").hidden = true;
  $("findings").hidden = false;
  for (const k of ["notes", "details", "chat"])
    $(k).setAttribute("aria-pressed", k === "notes");
};
document.addEventListener("keydown", (e) => {
  if (
    !e.ctrlKey &&
    !e.metaKey &&
    !e.altKey &&
    !e.target.matches("input,select,textarea") &&
    !$("help").open &&
    !$("library").open &&
    !$("pair").hidden &&
    D &&
    tab === 5 &&
    e.key.toLowerCase() === "n"
  )
    $("nextPeer")?.click();
});
function switchView(scaling) {
  $("pair").hidden = scaling;
  $("lab").hidden = !scaling;
  $("files").hidden = scaling || !payload?.downloads?.length;
  $("compare").classList.toggle("current", !scaling);
  $("scaling").classList.toggle("current", scaling);
  if (!scaling && D) drawMain();
}
$("compare").onclick = () => {
  switchView(false);
  if (location.pathname === "/public/workspace.html")
    history.replaceState(
      null,
      "",
      payload?.single
        ? "?run=" + encodeURIComponent(payload.comparison.b.run)
        : location.pathname,
    );
};
const libraryView = (() => {
  const dialog = $("library"),
    msg = $("libFeedback"),
    list = $("libList");
  let busy = false,
    loaded = false;
  const query = new URLSearchParams(location.search);
  const onServer = location.pathname === "/public/workspace.html";
  async function action(fn) {
    if (busy) return;
    busy = true;
    msg.textContent = "正在读取…";
    dialog.setAttribute("aria-busy", "true");
    try {
      await fn();
      msg.textContent = "";
    } catch (e) {
      msg.textContent = e.message;
      if (!dialog.open) $("message").textContent = e.message;
    } finally {
      busy = false;
      dialog.removeAttribute("aria-busy");
    }
  }
  function close() {
    dialog.close();
    if (new URLSearchParams(location.search).get("view") === "runs")
      history.replaceState(null, "", location.pathname);
  }
  async function analyzeRun(id, refresh = true) {
    if (refresh) await loadRuns();
    if (!runList.some((r) => r.run_dir === id && r.single !== false))
      throw Error("找不到该运行的 Trace，请刷新记录或检查采集结果。");
    paired = false;
    $("depth").value = "";
    configureRuns(false);
    $("target").value = id;
    ensurePair();
    close();
    if ($("pair").hidden) switchView(false);
    history.replaceState(null, "", "?run=" + encodeURIComponent(id));
    $("selectRuns").requestSubmit();
  }
  function render(data) {
    const { runs, reports } = data;
    $("libReports").hidden = !reports.length;
    $("libReport").replaceChildren(
      ...reports.map((name) => new Option(name, name)),
    );
    $("libBench").hidden = !runs.some((r) => r.timed);
    $("libCount").textContent = runs.length + " 条 · 最多显示 50 条";
    list.replaceChildren();
    if (!runs.length)
      list.textContent = "还没有运行。可以导入 Trace，或从实验启动页开始。";
    for (const r of runs) {
      const row = document.createElement("article");
      row.className = "row";
      const title = document.createElement("div"),
        desc = document.createElement("small");
      title.className = "libName";
      title.textContent = [r.model || r.run_dir, r.parallel]
        .filter(Boolean)
        .join(" · ");
      desc.textContent = [
        r.model ? r.run_dir : "",
        r.source,
        new Date(r.updated * 1000).toLocaleString(),
        r.rank_traces + " 个 Trace",
        r.timed ? "含计时文件" : "",
      ]
        .filter(Boolean)
        .join(" · ");
      title.append(desc);
      row.append(title);
      if (r.timed) {
        const check = document.createElement("input"),
          repeat = document.createElement("input");
        check.type = "checkbox";
        check.value = r.run_dir;
        check.setAttribute("aria-label", "选择 " + r.run_dir);
        repeat.type = "text";
        repeat.placeholder = "轮次";
        repeat.maxLength = 40;
        repeat.disabled = true;
        repeat.setAttribute("aria-label", r.run_dir + " 轮次");
        check.onchange = () => {
          repeat.disabled = !check.checked;
          if (check.checked) repeat.focus();
        };
        row.prepend(check);
        row.append(repeat);
      }
      if (r.rank_traces) {
        const button = document.createElement("button"),
          link = document.createElement("a");
        link.href =
          "/api/profile/archive?run_dir=" + encodeURIComponent(r.run_dir);
        link.textContent = "下载 Trace";
        button.textContent = "查看分析";
        button.onclick = () => action(() => analyzeRun(r.run_dir));
        row.append(link, button);
      }
      list.append(row);
    }
  }
  function open() {
    dialog.showModal();
    action(async () => render(await loadJSON("/api/library")));
  }
  async function report(params) {
    const d = await loadJSON("/api/library/scaling", params);
    close();
    switchView(true);
    history.replaceState(null, "", "?view=scaling");
    await $("file").onchange({
      target: {
        files: [new File([JSON.stringify(d)], params.report || "scaling.json")],
      },
    });
    loaded = !$("importError").textContent;
  }
  async function scaling() {
    if (!onServer || loaded) return;
    loaded = true;
    try {
      const { reports } = await loadJSON("/api/library");
      if (
        reports.length === 1 &&
        !$("lab").hidden &&
        $("workload").hidden &&
        !dialog.open
      )
        await report({ report: reports[0] });
      else loaded = false;
    } catch (e) {
      loaded = false;
      $("importError").textContent = e.message;
    }
  }
  async function init() {
    if (!onServer) return;
    $("runsTab").hidden = false;
    $("runsTab").onclick = open;
    $("libClose").onclick = close;
    $("libReload").onclick = open;
    $("libShow").onclick = () =>
      action(() => report({ report: $("libReport").value }));
    $("file").addEventListener("change", () => (loaded = true));
    $("libGenerate").onclick = () =>
      action(() => {
        const runs = Array.from(
          list.querySelectorAll("input:checked"),
          (el) => ({
            run: el.value,
            repeat: el
              .closest("article")
              .querySelector("input[type=text]")
              .value.trim(),
          }),
        );
        if (!runs.length || runs.some((r) => !r.repeat))
          throw Error("请勾选运行，并填写每条记录的轮次。");
        return report({ runs, hardware: $("libHardware").value });
      });
    $("libPick").onclick = () => {
      if (!busy && $("libLayers").reportValidity()) $("libFile").click();
    };
    $("libFile").onchange = () =>
      action(async () => {
        const f = $("libFile").files[0];
        $("libFile").value = "";
        if (!f) return;
        if (!f.size || f.size > 2 * 1024 ** 3)
          throw Error("请选择非空文件，最大 2 GiB。");
        msg.textContent = "正在上传并校验 GPU 事件，请稍候…";
        const params = new URLSearchParams({
          name: f.name,
          layers: $("libLayers").value || "0",
        });
        const res = await fetch("/api/library/import?" + params, {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: f,
        });
        const data = await res.json();
        if (!res.ok) throw Error(data.message || "导入失败");
        await analyzeRun(data.run);
      });
    const view = query.get("view");
    if (view === "runs") open();
    else if (view === "scaling") await scaling();
    else if (query.has("run"))
      await action(() => analyzeRun(query.get("run"), false));
    else if (!runList.length) open();
  }
  return { init, scaling };
})();

$("scaling").onclick = () => {
  switchView(true);
  if (location.pathname === "/public/workspace.html")
    history.replaceState(null, "", "?view=scaling");
  libraryView.scaling();
};
document.addEventListener("DOMContentLoaded", async () => {
  if (new URLSearchParams(location.search).get("view") === "scaling")
    switchView(true);
  await loadRuns(true);
  await libraryView.init();
});
