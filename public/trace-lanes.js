// Kernel-level timeline of one run: rank overview, stream lanes and window totals.
const traceLanes = (() => {
  const ROW = 24,
    RULER = 20,
    STRIP = 18,
    GUTTER = 64,
    MIN_WIDTH = 2;
  let focus = 0,
    loaded = null,
    serial = 0,
    timer = 0,
    selected = null,
    lit = null,
    band = null,
    hits = [];

  // Event: [id, name index, stream, start relative to the loaded window, duration].
  function pack(events, depth = 4) {
    const streams = new Map();
    for (const e of [...events].sort((x, y) => x[3] - y[3])) {
      const key = e[2] ?? "—";
      if (!streams.has(key)) streams.set(key, []);
      const rows = streams.get(key);
      let row = rows.find((r) => r.end <= e[3] + 0.001);
      if (!row) {
        if (rows.length < depth) rows.push((row = { end: 0, events: [] }));
        else row = rows[depth - 1];
      }
      row.events.push(e);
      row.end = Math.max(row.end, e[3] + e[4]);
    }
    return [...streams]
      .sort(([x], [y]) => String(x).localeCompare(String(y), "en", { numeric: true }))
      .flatMap(([stream, rows]) =>
        rows.map((r, i) => ({ stream, first: i === 0, events: r.events })),
      );
  }
  function totals(events, low, high) {
    const sums = new Map();
    for (const [, name, , ts, dur] of events) {
      const us = Math.min(ts + dur, high) - Math.max(ts, low);
      if (us <= 0) continue;
      const row = sums.get(name) || [name, 0, 0];
      row[1]++;
      row[2] += us;
      sums.set(name, row);
    }
    return [...sums.values()].sort((x, y) => y[2] - x[2]);
  }
  function tickStep(span, count) {
    const raw = span / count,
      power = 10 ** Math.floor(Math.log10(raw));
    return [1, 2, 5, 10].map((n) => n * power).find((n) => n >= raw);
  }

  const ranks = () => D.timeline.b.ranks;
  const clock = (v) =>
    width > 3000 ? f(v / 1000, width > 30000 ? 1 : 2) + " ms" : f(v, width > 60 ? 0 : 2) + " μs";
  const tint = (kind) => colors[kind] || colors.comm_xfer;
  const covers = () =>
    loaded &&
    loaded.focus === focus &&
    start >= loaded.low - 0.01 &&
    start + width <= loaded.high + 0.01 &&
    (loaded.complete ||
      (Math.abs(start - loaded.low) < 0.01 &&
        Math.abs(start + width - loaded.high) < 0.01));

  function surface(id, height) {
    const el = $(id),
      w = el.clientWidth,
      scale = devicePixelRatio || 1;
    el.style.height = height + "px";
    el.width = Math.round(w * scale);
    el.height = Math.round(height * scale);
    const g = el.getContext("2d");
    g.scale(scale, scale);
    g.font = "11px " + getComputedStyle(document.body).getPropertyValue("--mono");
    g.textBaseline = "middle";
    return [g, w];
  }
  function drawOverview() {
    const list = ranks(),
      [g, w] = surface("tlOverview", list.length * (STRIP + 4)),
      x = (t) => GUTTER + (t / windowMax) * (w - GUTTER);
    list.forEach((r, i) => {
      const y = i * (STRIP + 4);
      g.globalAlpha = i === focus ? 1 : 0.55;
      for (const [low, high, kind] of r.spans) {
        g.fillStyle = colors[kind];
        g.fillRect(x(low), y, Math.max(0.6, x(high) - x(low)), STRIP);
      }
      g.globalAlpha = 1;
      g.fillStyle = i === focus ? "#6be1c8" : "#a6b9d1";
      g.fillText("Rank " + r.rank, 2, y + STRIP / 2);
    });
    const bottom = list.length * (STRIP + 4) - 4;
    g.fillStyle = "#070c14b8";
    g.fillRect(GUTTER, 0, x(start) - GUTTER, bottom);
    g.fillRect(x(start + width), 0, w - x(start + width), bottom);
    g.strokeStyle = "#ecf2ff";
    g.strokeRect(
      x(start) + 0.5,
      0.5,
      Math.max(2, x(start + width) - x(start) - 1),
      bottom - 1,
    );
  }
  function drawLanes() {
    const own = loaded?.focus === focus,
      rows = own ? loaded.rows : [],
      height = RULER + Math.max(3, rows.length) * ROW,
      [g, w] = surface("tlLanes", height),
      x = (t) => GUTTER + ((t - start) / width) * (w - GUTTER);
    hits = [];
    const step = tickStep(width, Math.max(3, Math.floor(w / 140)));
    for (let t = Math.ceil(start / step) * step; t <= start + width; t += step) {
      g.fillStyle = "#26374d";
      g.fillRect(x(t), RULER - 4, 1, height);
      g.fillStyle = "#a6b9d1";
      g.fillText(clock(t), Math.min(x(t) + 4, w - 58), 8);
    }
    rows.forEach((row, i) => {
      const y = RULER + i * ROW;
      if (row.first) {
        g.fillStyle = "#33465f";
        g.fillRect(0, y, w, 1);
        g.fillStyle = "#c6d6ee";
        g.fillText("Stream " + row.stream, 2, y + ROW / 2);
      }
      g.save();
      g.beginPath();
      g.rect(GUTTER, y, w - GUTTER, ROW);
      g.clip();
      for (const e of row.events) {
        const low = loaded.low + e[3];
        if (low > start + width || low + e[4] < start) continue;
        const left = x(low),
          size = Math.max(0.8, x(low + e[4]) - left),
          [name, kind] = loaded.names[e[1]];
        g.globalAlpha = lit == null || lit === e[1] ? 1 : 0.22;
        g.fillStyle = tint(kind);
        g.fillRect(left, y + 3, size, ROW - 5);
        if (selected === e[0]) {
          g.strokeStyle = "#ffffff";
          g.lineWidth = 2;
          g.strokeRect(left, y + 3, Math.max(size, 3), ROW - 5);
        }
        const visible = Math.min(left + size, w) - Math.max(left, GUTTER);
        if (visible > 46) {
          g.save();
          g.beginPath();
          g.rect(Math.max(left, GUTTER) + 4, y, visible - 8, ROW);
          g.clip();
          g.fillStyle = "#0a1626";
          g.fillText(
            breakdownView.shortName(name),
            Math.max(left, GUTTER) + 5,
            y + ROW / 2 + 1,
          );
          g.restore();
        }
        hits.push([left, Math.max(size, 3), y, e]);
      }
      g.restore();
    });
    if (band) {
      g.fillStyle = "#e0efff1c";
      g.fillRect(x(band[0]), RULER, x(band[1]) - x(band[0]), height);
      g.fillStyle = "#e0efffa0";
      g.fillRect(x(band[0]), RULER, 1, height);
      g.fillRect(x(band[1]), RULER, 1, height);
    }
  }
  function windowRecord() {
    const r = ranks()[focus],
      rows = loaded && covers() ? visibleTotals() : [];
    return record(
      clock(start) + " – " + clock(start + width),
      (payload.source_only ? "原始事件" : "代表步") + " · Rank " + r.rank,
      [
        ["窗口长度", breakdownView.time(width)],
        ...rows
          .slice(0, 6)
          .map(([i, calls, us]) => [
            breakdownView.shortName(loaded.names[i][0]),
            breakdownView.time(us) + " · " + calls + " 次",
          ]),
      ],
      "按当前窗口裁剪后累加。同时运行的 Kernel 会各自计入。",
      { range: [start, start + width, focus, focus], zoom: [start, width] },
    );
  }
  function visibleTotals() {
    return loaded.complete
      ? totals(loaded.events, start - loaded.low, start + width - loaded.low)
      : loaded.kernels;
  }
  function drawTable() {
    evidence = [];
    if (!covers()) {
      $("tlTable").classList.add("stale");
      return;
    }
    $("tlTable").classList.remove("stale");
    const rows = visibleTotals(),
      top = Math.max(0.001, ...rows.map((r) => r[2])),
      hidden = loaded.complete ? 0 : loaded.kernel_names - rows.length;
    $("tlNote").textContent = !rows.length
      ? "这个窗口内没有 GPU 事件。"
      : loaded.complete
        ? "窗口内 " +
          rows.reduce((n, r) => n + r[1], 0) +
          " 个事件，" +
          rows.length +
          " 种 Kernel"
        : "共 " +
          loaded.total.toLocaleString() +
          " 个事件，泳道只画最长的 " +
          loaded.events.length.toLocaleString() +
          " 个，放大后可看其余；下表统计完整" +
          (hidden > 0 ? "，另有 " + hidden + " 种未列出" : "") +
          "。";
    $("tlTable").innerHTML = rows.length
      ? '<table class="bdTable"><thead><tr><th>窗口内的 Kernel</th><th>累计耗时</th><th>占窗口</th><th>次数</th></tr></thead><tbody>' +
        rows
          .slice(0, 40)
          .map(([i, calls, us]) => {
            const [name, kind] = loaded.names[i];
            const r = record(
              breakdownView.shortName(name),
              breakdownView.kindNames[kind] + " · Rank " + ranks()[focus].rank,
              [
                ["窗口内耗时", breakdownView.time(us)],
                ["次数", calls],
                ["单次平均", f(us / calls, 2) + " μs"],
                ["完整名称", name],
              ],
              "只统计当前窗口，跨越边界的事件按窗口裁剪。",
              { value: breakdownView.time(us), search: name, rank: ranks()[focus].rank },
            );
            return (
              '<tr tabindex="0" data-name="' +
              i +
              '"' +
              bind(r) +
              '><td title="' +
              esc(name) +
              '"><b>' +
              esc(breakdownView.shortName(name)) +
              "</b><small>" +
              point(breakdownView.kindNames[kind], tint(kind)) +
              '</small></td><td><div class="durationCell" style="--duration:' +
              (us / top) * 100 +
              '%">' +
              breakdownView.time(us) +
              "</div></td><td>" +
              f((us / width) * 100, 1) +
              "%</td><td>" +
              calls +
              "</td></tr>"
            );
          })
          .join("") +
        "</tbody></table>"
      : "";
    $("tlTable")
      .querySelectorAll("[data-name]")
      .forEach((row) =>
        row.addEventListener("click", () => {
          lit = lit === +row.dataset.name ? null : +row.dataset.name;
          drawLanes();
        }),
      );
    mark();
  }
  async function load() {
    const id = ++serial,
      index = focus,
      low = start,
      high = start + width,
      track = ranks()[index];
    $("tlNote").textContent = "正在读取事件，首次访问需要建立索引…";
    try {
      const data = await loadJSON("/api/analysis/events", {
        run: payload.comparison.b.run,
        file_index: track.file_index,
        version: payload.trace_versions.b,
        view: "lanes",
        window_us: [low + track.origin_us, high + track.origin_us],
      });
      if (id !== serial || tab !== 1 || !$("tlLanes")) return;
      const names = data.names;
      if (lit != null) {
        const previous = loaded?.names[lit]?.[0];
        lit = names.findIndex((n) => n[0] === previous);
        if (lit < 0) lit = null;
      }
      loaded = {
        ...data,
        focus: index,
        low,
        high,
        rows: pack(data.events),
        complete: data.events.length === data.total,
      };
      update();
    } catch (err) {
      if (id === serial && $("tlNote")) $("tlNote").textContent = err.message;
    }
  }
  function update() {
    drawOverview();
    drawLanes();
    drawTable();
    const all = width >= windowMax - 0.01;
    $("tlReset").disabled = all;
    viewDefault = windowRecord();
    interval = all ? null : viewDefault;
    if (covers() && chosen?.range) inspect(viewDefault);
    if (!covers()) {
      clearTimeout(timer);
      timer = setTimeout(load, 120);
    }
  }
  function view(low, size) {
    width = Math.max(MIN_WIDTH, Math.min(windowMax, size));
    start = Math.max(0, Math.min(windowMax - width, low));
    update();
  }
  const zoom = (factor, at = start + width / 2) =>
    view(at - (at - start) * factor, width * factor);
  function pickEvent(e) {
    const [name, kind] = loaded.names[e[1]],
      rank = ranks()[focus].rank;
    selected = e[0];
    drawLanes();
    inspect(
      record(
        breakdownView.shortName(name),
        "Rank " + rank + " · Stream " + (e[2] ?? "—") + " · #" + e[0],
        [
          ["耗时", f(e[4], 3) + " μs"],
          ["起点", f(loaded.low + e[3], 2) + " μs"],
          ["类型", breakdownView.kindNames[kind]],
          ["完整名称", name],
        ],
        "起点相对" +
          (payload.source_only ? "该 Rank 首个 GPU 事件。" : "代表步起点。") +
          "打开源事件可查看它由哪个 CPU 算子下发。",
        { value: f(e[4], 2) + " μs", tint: tint(kind), s: "b", rank, eventID: e[0] },
      ),
    );
  }
  function bindOverview() {
    const el = $("tlOverview");
    let from = null;
    const at = (e) => {
      const box = el.getBoundingClientRect();
      return (
        Math.max(0, Math.min(1, (e.clientX - box.left - GUTTER) / (box.width - GUTTER))) *
        windowMax
      );
    };
    el.onpointerdown = (e) => {
      const row = Math.floor(
        (e.clientY - el.getBoundingClientRect().top) / (STRIP + 4),
      );
      from = { t: at(e), row: Math.max(0, Math.min(ranks().length - 1, row)), x: e.clientX };
      el.setPointerCapture(e.pointerId);
    };
    el.onpointercancel = () => (from = null);
    el.onpointerup = (e) => {
      if (!from) return;
      const { t, row, x } = from,
        to = at(e);
      from = null;
      band = null;
      setFocus(row);
      if (Math.abs(e.clientX - x) > 4) view(Math.min(t, to), Math.abs(to - t));
      else update();
    };
  }
  function bindLanes() {
    const el = $("tlLanes");
    let from = null;
    const unit = () => width / (el.clientWidth - GUTTER);
    const at = (e) =>
      start + (e.clientX - el.getBoundingClientRect().left - GUTTER) * unit();
    const hit = (e) => {
      const box = el.getBoundingClientRect(),
        x = e.clientX - box.left,
        y = e.clientY - box.top;
      return hits.findLast(
        ([left, size, top]) =>
          x >= left - 1 && x <= left + size + 1 && y >= top && y < top + ROW,
      )?.[3];
    };
    el.onpointerdown = (e) => {
      from = { x: e.clientX, start, moved: false };
      el.setPointerCapture(e.pointerId);
    };
    el.onpointermove = (e) => {
      if (!from) {
        const found = hit(e);
        el.title = found
          ? loaded.names[found[1]][0] + "\n" + f(found[4], 2) + " μs"
          : "";
        return;
      }
      if (Math.abs(e.clientX - from.x) > 3) from.moved = true;
      if (from.moved) view(from.start - (e.clientX - from.x) * unit(), width);
    };
    el.onpointercancel = () => (from = null);
    el.onpointerup = (e) => {
      const moved = from?.moved;
      from = null;
      const found = !moved && hit(e);
      if (found) pickEvent(found);
    };
    el.ondblclick = (e) => zoom(0.4, at(e));
    el.addEventListener(
      "wheel",
      (e) => {
        if (!e.ctrlKey && !e.metaKey) return;
        e.preventDefault();
        zoom(e.deltaY > 0 ? 1.25 : 0.8, at(e));
      },
      { passive: false },
    );
    el.onkeydown = (e) => {
      const act = {
        ArrowLeft: () => view(start - width * 0.2, width),
        ArrowRight: () => view(start + width * 0.2, width),
        "+": () => zoom(0.5),
        "=": () => zoom(0.5),
        "-": () => zoom(2),
        0: () => view(0, windowMax),
      }[e.key];
      if (!act || e.ctrlKey || e.metaKey || e.altKey) return;
      e.preventDefault();
      act();
    };
  }
  function setFocus(i) {
    if (i === focus) return;
    focus = i;
    selected = null;
    $("tlRank").value = i;
  }
  function render() {
    if (!D.timeline.b?.ranks?.length || !windowMax)
      return unavailable("没有可显示的时间轴。");
    if (interval) {
      const [low, high, index] = interval.range;
      focus = index;
      band = high - low < width * 0.98 ? [low, high] : null;
    } else band = null;
    focus = Math.min(focus, ranks().length - 1);
    const kinds = ["gemm", "attention", "moe", "linear", "other", "memcpy", "comm"];
    const legend = (items) =>
      '<div class="legend">' +
      items.map(([name, c]) => "<span>" + point(name, c) + "</span>").join("") +
      "</div>";
    $("canvas").innerHTML =
      '<div class="block tl"><div class="row tlHead"><h2>' +
      (payload.source_only ? "整段采集" : "代表步") +
      '</h2><select id="tlRank" aria-label="Rank">' +
      ranks()
        .map((r, i) => '<option value="' + i + '">Rank ' + r.rank + "</option>")
        .join("") +
      '</select>' +
      legend(
        [
          ["计算", "compute"],
          ["通信", "comm_xfer"],
          ["等待", "comm_wait"],
          ["重叠", "overlap"],
          ["空闲", "idle"],
        ]
          .filter(([, k]) => ranks().some((r) => r.spans.some((s) => s[2] === k)))
          .map(([name, k]) => [name, colors[k]]),
      ) +
      '<div class="row ml"><button id="tlOut" aria-label="缩小" title="缩小">−</button><button id="tlIn" aria-label="放大" title="放大">＋</button><button id="tlReset">全览</button></div></div>' +
      '<canvas id="tlOverview" aria-label="各 Rank 概览，拖动选择窗口"></canvas>' +
      '<div class="row tlHead"><h2>Kernel 泳道</h2>' +
      legend(kinds.map((k) => [breakdownView.kindNames[k], tint(k)])) +
      '</div><p class="bdNote">在概览上拖动选取时间段。泳道可拖动平移，双击或 Ctrl + 滚轮缩放，点击 Kernel 查看详情。</p>' +
      '<div class="tlScroll"><canvas id="tlLanes" tabindex="0" aria-label="Kernel 泳道，方向键平移，加减号缩放"></canvas></div>' +
      '<p class="bdNote" id="tlNote" role="status"></p><div id="tlTable" class="tableScroll"></div></div>';
    $("tlRank").value = focus;
    $("tlRank").onchange = (e) => {
      setFocus(+e.target.value);
      update();
    };
    $("tlOut").onclick = () => zoom(2);
    $("tlIn").onclick = () => zoom(0.5);
    $("tlReset").onclick = () => {
      band = null;
      view(0, windowMax);
    };
    singleTrack = (index, event) => {
      const low = event?.[0] ?? 0,
        high = event?.[1] ?? windowMax;
      return record(
        clock(low) + " – " + clock(high),
        "Rank " + ranks()[index].rank,
        [["时长", breakdownView.time(high - low)]],
        "从其他视图定位到的时间段。",
        { range: [low, high, index, index], zoom: [start, width] },
      );
    };
    bindOverview();
    bindLanes();
    trackWatch = new ResizeObserver(() => {
      if ($("tlLanes")) {
        drawOverview();
        drawLanes();
      }
    });
    trackWatch.observe($("canvas"));
    update();
    return viewDefault;
  }
  function reset() {
    serial++;
    clearTimeout(timer);
    loaded = selected = lit = band = null;
    focus = 0;
  }
  if (typeof module !== "undefined") module.exports = { pack, totals, tickStep };
  return { render, reset };
})();
