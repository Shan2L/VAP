// Single-run answer to "where does the time go": categories, kernels, gaps and layers.
const breakdownView = (() => {
  const kindOf = {
    gemm: "gemm",
    attention: "attention",
    moe: "moe",
    linear: "linear",
    other: "other",
    memcpy: "memcpy",
    overlap: "comm",
    comm_xfer: "comm",
    comm_wait: "comm",
    comm_unmatched: "comm",
    pp_xfer: "comm",
  };
  const kindNames = {
    gemm: "GEMM",
    attention: "Attention",
    moe: "MoE",
    linear: "线性注意力",
    other: "其他计算",
    memcpy: "复制",
    comm: "通信",
  };
  const groups = [
    [
      "compute",
      "计算",
      ["gemm", "attention", "moe", "linear", "other", "memcpy", "overlap"],
    ],
    [
      "communication",
      "暴露通信",
      ["comm_xfer", "comm_wait", "comm_unmatched", "pp_xfer"],
    ],
    ["pipeline", "流水线气泡", ["bubble"]],
    ["idle", "空闲", ["idle"]],
  ];
  const notes = {
    gemm: "矩阵乘。先看单次耗时，再看调用次数，两者都会推高总时间。",
    attention: "Attention 及 KV 读写。耗时会随上下文长度和活跃序列数增加。",
    moe: "专家计算，以及路由和专家分组。没有这张卡的专用参数时，vLLM 会用默认参数，可能偏慢。",
    linear: "线性注意力层的状态更新与卷积。",
    other: "归一化、激活、采样等其余计算。数量多而单次很短时，留意下发开销。",
    memcpy: "显存复制与填充。",
    overlap: "通信与计算同时进行，这部分通信没有额外占用时间。",
    comm_xfer: "没有被计算掩盖的通信传输。",
    comm_wait: "先到的卡在等同组其他卡。等待时长不能说明是谁拖慢了整组。",
    comm_unmatched: "没有找到完整的同组成员，无法区分传输与等待。",
    pp_xfer: "流水线阶段之间的传输。",
    bubble: "流水线阶段在等上一阶段的数据。",
    idle: "这段时间 GPU 上没有事件。可能来自 CPU 下发、同步或调度间隙，需结合 CPU 事件确认。",
  };
  const units = { step: "每步", token: "每 token", trace: "整段采集" };
  const limit = 60;
  let category = null,
    mode = "kernel",
    query = "",
    order = "us";

  const add = (values, keys) => keys.reduce((n, k) => n + (values[k] || 0), 0);
  const totalOf = (values) => Object.values(values).reduce((x, y) => x + y, 0);
  function shortName(name) {
    return (
      name.match(/MT\d+x\d+x\d+/)?.[0] ||
      name
        .replace(/^void /, "")
        .split(/[<(]/)[0]
        .replace(/^(\w+::)+/, "") ||
      name
    );
  }
  function select(rows, kind, text, by) {
    const needle = text.trim().toLowerCase();
    const score = {
      us: (r) => r.us,
      each: (r) => (r.calls ? r.us / r.calls : 0),
      calls: (r) => r.calls,
    }[by];
    return rows
      .filter(
        (r) =>
          (!kind || r.kind === kind) && r.name.toLowerCase().includes(needle),
      )
      .sort((x, y) => score(y) - score(x));
  }
  function longestGaps(ranks, kind, count) {
    return ranks
      .flatMap((r) =>
        r.spans
          .filter(([, , k]) => k === kind)
          .map(([low, high]) => ({ rank: r.rank, low, high })),
      )
      .sort((x, y) => y.high - y.low - (x.high - x.low))
      .slice(0, count);
  }
  const share = (v, total) =>
    total ? ((v / total) * 100).toFixed(1) + "%" : "—";
  const time = (v) => (v >= 1000 ? ms(v) : f(v, 1) + " μs");
  const names = { overlap: "被掩盖的通信", comm_unmatched: "通信（未细分）" };
  const labelOf = (k) => names[k] || rankLabels[rankKeys.indexOf(k)];
  const unit = () => units[D.breakdown.unit];

  function categoryRecord(k, total) {
    const v = D.breakdown.values[k];
    return record(
      labelOf(k),
      unit() + " · 各卡平均",
      [
        ["耗时", time(v)],
        ["占总时间", share(v, total)],
      ],
      notes[k],
      { value: time(v), tint: colors[k] },
    );
  }
  function kernelRecord(row, total) {
    return record(
      shortName(row.name),
      kindNames[row.kind] + " · " + unit() + " · 各卡平均",
      [
        ["累计耗时", time(row.us)],
        ["相当于总时间", share(row.us, total)],
        ["调用次数", f(row.calls, 1).replace(".0", "")],
        ["单次平均", row.calls ? f(row.us / row.calls, 2) + " μs" : "—"],
        ["完整名称", row.name],
      ],
      "累计耗时同时受调用次数和单次耗时影响。同名 Kernel 可能包含不同形状，对比前先核对源事件。",
      { value: time(row.us), tint: "var(--blue)", search: row.name },
    );
  }
  function kernelTable(total) {
    const data = D.breakdown,
      kind = category && kindOf[category],
      rows = select(data.kernels, kind, query, order),
      shown = rows.slice(0, limit),
      top = Math.max(0.001, ...rows.map((r) => r.us));
    if (!shown.length)
      return '<div class="noMatches">没有匹配的 Kernel，请调整关键词或分类。</div>';
    const rest = rows.length - shown.length;
    return (
      '<table class="bdTable"><thead><tr><th>Kernel</th><th>累计耗时</th><th>占比</th><th>次数</th><th>单次 μs</th></tr></thead><tbody>' +
      shown
        .map(
          (r) =>
            '<tr tabindex="0"' +
            bind(kernelRecord(r, total)) +
            '><td title="' +
            esc(r.name) +
            '"><b>' +
            esc(shortName(r.name)) +
            "</b><small>" +
            point(kindNames[r.kind], colors[r.kind] || colors.comm_xfer) +
            '</small></td><td><div class="durationCell" style="--duration:' +
            (r.us / top) * 100 +
            '%">' +
            time(r.us) +
            "</div></td><td>" +
            share(r.us, total) +
            "</td><td>" +
            f(r.calls, 1).replace(".0", "") +
            "</td><td>" +
            (r.calls ? f(r.us / r.calls, 2) : "—") +
            "</td></tr>",
        )
        .join("") +
      "</tbody></table>" +
      (rest > 0
        ? '<p class="bdNote">另有 ' + rest + " 种未显示，可用搜索查找。</p>"
        : "") +
      (data.omitted_us
        ? '<p class="bdNote">共 ' +
          data.kernel_names +
          " 种 Kernel，这里保留耗时最长的 " +
          data.kernels.length +
          " 种，其余合计 " +
          time(data.omitted_us) +
          "。</p>"
        : "")
    );
  }
  function gapTable() {
    const list = longestGaps(D.timeline.b?.ranks || [], category, 12);
    if (!list.length)
      return '<div class="noMatches">代表步中没有可定位的空隙。</div>';
    const top = list[0].high - list[0].low;
    return (
      '<table class="bdTable gaps"><thead><tr><th>代表步中最长的空隙</th><th>起点</th><th>时长</th></tr></thead><tbody>' +
      list
        .map((g) => {
          const length = g.high - g.low;
          const r = record(
            labelOf(category) + " · Rank " + g.rank,
            "代表步 · 按时间轴分桶",
            [
              ["起点", time(g.low)],
              ["时长", time(length)],
            ],
            notes[category],
            {
              value: time(length),
              tint: colors[category],
              jump: 1,
              s: "b",
              rank: g.rank,
              eventWindow: [g.low, g.high],
            },
          );
          return (
            '<tr tabindex="0"' +
            bind(r) +
            "><td><b>Rank " +
            g.rank +
            "</b></td><td>" +
            time(g.low) +
            '</td><td><div class="durationCell" style="--duration:' +
            (length / top) * 100 +
            '%">' +
            time(length) +
            "</div></td></tr>"
          );
        })
        .join("") +
      "</tbody></table>"
    );
  }
  function layerChart() {
    const layers = D.breakdown.layers;
    const keys = category
      ? [[category, labelOf(category), [category]]]
      : groups;
    const top = Math.max(
      0.001,
      ...layers.map((l) => keys.reduce((n, g) => n + add(l.values, g[2]), 0)),
    );
    return (
      '<div class="bdLayers">' +
      layers
        .map((l, i) => {
          const all = totalOf(l.values);
          const r = record(
            l.label,
            unit() + " · 各卡平均",
            rankKeys
              .filter((k) => l.values[k] > 0)
              .map((k) => [labelOf(k), time(l.values[k])]),
            "层边界按每层的通信标记划分。pre 和 post 是首层之前与末层之后的部分。",
            { value: time(all), tint: "var(--blue)" },
          );
          return (
            "<button" +
            bind(r) +
            ' aria-label="' +
            esc(l.label) +
            " " +
            time(all) +
            '" title="' +
            esc(l.label) +
            " · " +
            time(all) +
            '"><span>' +
            keys
              .map(
                ([k, , members]) =>
                  '<i style="height:' +
                  (add(l.values, members) / top) * 100 +
                  "%;background:" +
                  colors[k] +
                  '"></i>',
              )
              .join("") +
            "</span><small>" +
            (i % Math.ceil(layers.length / 16) === 0 ? esc(l.label) : "") +
            "</small></button>"
          );
        })
        .join("") +
      '</div><p class="bdNote">柱高为该层耗时' +
      (category ? "中的「" + labelOf(category) + "」部分" : "") +
      "，最高 " +
      time(top) +
      "。点击查看明细。</p>"
    );
  }
  function drawList(total) {
    evidence = [];
    const gaps = category === "idle" || category === "bubble";
    const byLayer = mode === "layer" && D.breakdown.layers.length > 0;
    $("bdTools").hidden = gaps || byLayer;
    $("bdList").innerHTML = byLayer
      ? layerChart()
      : gaps
        ? gapTable()
        : kernelTable(total);
    $("bdFoot").hidden = gaps || byLayer;
    mark();
  }
  function render() {
    const data = D.breakdown;
    if (!data) return unavailable("当前结果没有拆解数据，请重新解析。");
    const values = data.values,
      total = totalOf(values),
      present = rankKeys.filter((k) => values[k] > 0),
      sums = groups
        .map(([k, name, members]) => [k, name, add(values, members)])
        .filter((g) => g[2] > 0);
    if (!present.length) return unavailable("这个阶段没有可拆解的 GPU 时间。");
    if (category && !(values[category] > 0)) category = null;
    const steps = D.steps?.b;
    $("canvas").innerHTML =
      '<div class="block bdTop"><div class="bdHead"><div><small>' +
      unit() +
      " GPU 时间</small><strong>" +
      ms(total) +
      '</strong></div><div class="bdGroups">' +
      sums
        .map(
          ([k, name, v]) =>
            '<div style="--color:' +
            colors[k] +
            '"><small>' +
            name +
            "</small><b>" +
            share(v, total) +
            "</b></div>",
        )
        .join("") +
      '</div></div><div class="bdBar" role="group" aria-label="时间分类">' +
      present
        .map(
          (k) =>
            '<button data-cat="' +
            k +
            '" style="flex-grow:' +
            values[k] / total +
            ";--c:" +
            colors[k] +
            '" title="' +
            labelOf(k) +
            " " +
            time(values[k]) +
            '" aria-label="' +
            labelOf(k) +
            " " +
            time(values[k]) +
            '">' +
            (values[k] / total > 0.06 ? share(values[k], total) : "") +
            "</button>",
        )
        .join("") +
      '</div><div class="bdLegend">' +
      present
        .map(
          (k) =>
            '<button data-cat="' +
            k +
            '">' +
            point(labelOf(k), colors[k]) +
            "<b>" +
            time(values[k]) +
            "</b></button>",
        )
        .join("") +
      '</div></div><div class="block bdBody"><div class="row bdTitle"><h2 id="bdCaption"></h2>' +
      (data.layers.length
        ? pill(["按 Kernel", "按层"], mode === "layer" ? 1 : 0, "bdMode")
        : "") +
      '<div class="row ml" id="bdTools"><input id="bdSearch" type="search" maxlength="256" placeholder="搜索 Kernel" aria-label="搜索 Kernel"><select id="bdSort" aria-label="排序"><option value="us">按累计耗时</option><option value="each">按单次耗时</option><option value="calls">按次数</option></select></div></div><div id="bdList" class="tableScroll"></div><p class="bdNote" id="bdFoot">Kernel 按时长累加，同时运行的会各自计入；上方分类按时刻划分，不重复。</p></div>';
    const update = () => {
      $("canvas")
        .querySelectorAll("[data-cat]")
        .forEach((el) =>
          el.setAttribute("aria-pressed", el.dataset.cat === category),
        );
      $("canvas").querySelector(".bdTop").classList.toggle("bdFiltered", !!category);
      $("bdCaption").textContent = category
        ? labelOf(category)
        : payload.source_only
          ? "整段采集的构成"
          : steps + " 步平均的构成";
      drawList(total);
    };
    $("canvas")
      .querySelectorAll("[data-cat]")
      .forEach(
        (el) =>
          (el.onclick = () => {
            category = category === el.dataset.cat ? null : el.dataset.cat;
            update();
            if (category) inspect(categoryRecord(category, total));
          }),
      );
    if ($("bdMode"))
      handlePill("bdMode", (i) => {
        mode = i ? "layer" : "kernel";
        Array.from($("bdMode").children).forEach((el, j) =>
          el.setAttribute("aria-pressed", i === j),
        );
        update();
      });
    $("bdSearch").value = query;
    $("bdSearch").oninput = (e) => {
      query = e.target.value;
      drawList(total);
    };
    $("bdSort").value = order;
    $("bdSort").onchange = (e) => {
      order = e.target.value;
      drawList(total);
    };
    update();
    const largest = present.reduce((x, y) => (values[y] > values[x] ? y : x));
    return categoryRecord(category || largest, total);
  }
  function reset() {
    category = null;
    query = "";
  }
  if (typeof module !== "undefined")
    module.exports = { shortName, select, longestGaps };
  return { render, reset, shortName, kindNames, time };
})();
