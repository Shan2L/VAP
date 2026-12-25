// The timed benchmark over time: one screen each for the service, cards, requests and host.
const runtimeView = (() => {
  const W = 900,
    H = 100,
    ink = { a: "#8b9bb8", b: "#6be1c8" },
    lines = ["#6be1c8", "#7fb0ff", "#ffb466", "#d59bff", "#ff8fa3", "#c6e36b", "#5fd3ff", "#e8d3a0"];
  const digits = (x) => (Math.abs(x) < 10 ? 1 : 0);
  const SERVICE = [
    ["输出速度", " tok/s", (r) => r.out_tok_s],
    ["输入速度", " tok/s", (r) => r.in_tok_s],
    ["每步 token", "", (r) => r.step_tokens],
    ["每步耗时", " ms", (r) => r.step_ms],
    ["token 间隔", " ms", (r) => r.itl_ms],
    ["首 token", " ms", (r) => r.ttft_ms],
    ["在跑的请求", "", (r) => r.running],
    ["排队的请求", "", (r) => r.waiting],
    ["KV 缓存", "%", (r) => (r.kv == null ? null : 100 * r.kv), 100],
    ["读显存", " GB/s", (r) => r.read_gb_s],
    ["用到算力", " T/s", (r) => r.used_tops],
  ];
  const HOST = [
    ["CPU 平均", "%", (r) => r.host?.cpu, 100],
    ["最忙的线程", "%", (r) => r.host?.cpu_max, 100],
    ["可用内存", " GiB", (r) => r.host?.free_gib],
  ];
  // Name, unit, which value the table shows, limit of a card.
  const CARD = {
    busy: ["GPU 忙", "%", "avg", () => 100],
    mem_busy: ["显存忙", "%", "avg", () => 100],
    power_w: ["功耗", " W", "avg", (c) => c.cap_w],
    mhz: ["核心频率", " MHz", "avg"],
    mem_mhz: ["显存频率", " MHz", "avg"],
    junction_c: ["核心最热", " °C", "max", (c) => c.limits_c.junction],
    mem_c: ["显存最热", " °C", "max", (c) => c.limits_c.mem],
    vram_gib: ["显存占用", " GiB", "max"],
    gtt_gib: ["借用主存", " GiB", "max"],
  };
  const GENERATION = { 8: "Gen3", 16: "Gen4", 32: "Gen5", 64: "Gen6" };
  const THROTTLE = { power: "功耗", current: "电流", heat: "温度" };
  const ENDED = { length: "达到长度", stop: "自然结束", abort: "被取消", error: "出错", repetition: "重复而停" };
  const PHASES = { queue: ["排队", "#ffb466"], prefill: ["prefill", "#7fb0ff"], decode: ["decode", "#6be1c8"] };
  const percent = (x) => f(100 * x, x < 0.1 && x ? 1 : 0) + "%";
  // Name, what it means, text for one run; a fact no run has is left out.
  const FACTS = [
    ["完成的请求", "为什么结束", (l) => Object.entries(l.requests?.ended || {}).map(([k, v]) => (ENDED[k] || esc(k)) + " " + f(v, 0)).join("，")],
    ["每个输出 token 耗电", "所有卡的功耗除以输出 token", (l) => (l.joules_per_token ? f(l.joules_per_token, 2) + " J" : "")],
    ["前缀缓存命中", "不用重新计算的输入 token", (l) => (l.prefix_hit == null ? "" : percent(l.prefix_hit))],
    ["被中途抢占", "KV 缓存不够时要重新计算", (l) => (l.preemptions == null ? "" : f(l.preemptions, 0) + " 次")],
    ["投机解码", "草稿 token 被接受的比例", (l) => (l.requests?.tokens_per_draft
      ? "接受 " + percent(l.requests.draft_accepted) + "，每次得到 " + f(l.requests.tokens_per_draft, 2) + " token" : "")],
    ["图模式", "decode 步怎么执行，none 是逐个启动", (l) => (l.requests?.graphs
      ? Object.entries(l.requests.graphs).map(([k, v]) => esc(k) + " " + percent(v)).join("，") + "，填充 " + percent(l.requests.padding) : "")],
  ];
  // What the side panel says about the whole run.
  const SUMMARY = [
    ["平均在跑的请求", (l) => (l.running == null ? "" : f(l.running, 1))],
    ["平均排队的请求", (l) => (l.waiting == null ? "" : f(l.waiting, 1))],
    ["KV 缓存最高", (l) => (l.kv_max == null ? "" : percent(l.kv_max))],
    ["被中途抢占", (l) => (l.preemptions == null ? "" : f(l.preemptions, 0) + " 次")],
    ["每个输出 token 耗电", (l) => (l.joules_per_token ? f(l.joules_per_token, 2) + " J" : "")],
  ];
  const reasons = {
    kv_tokens: "KV 缓存容量相差超过 5%",
    kv_blocked: "有请求因 KV 缓存已满而排队",
    preemptions: "有请求被中途抢占",
  };
  let shown = {},
    seconds = 1,
    metric = "junction_c",
    view = "service",
    side = "b";

  const present = (runtime) => Object.entries(runtime || {}).filter(([, data]) => data?.rows.length);
  const average = (values) => values.reduce((a, b) => a + b, 0) / values.length;
  const points = (rows, read) => rows.map((r) => [r.s, read(r)]).filter(([, y]) => Number.isFinite(y));
  const value = (x, unit) => (Number.isFinite(x) ? f(x, digits(x)) + unit : "—");
  const height = (v, low, high) => H - 3 - ((v - low) / (high - low || 1)) * (H - 6);
  const curve = (line, low, high, color, node = "") =>
    '<polyline fill="none" stroke-width="1.6" vector-effect="non-scaling-stroke" stroke="' + color + '" data-node="' + esc(node) + '" points="' +
    line.map(([x, v]) => f((x / seconds) * W, 1) + "," + f(height(v, low, high), 1)).join(" ") + '"/>';
  const plot = (name, inner) =>
    '<div class="rtPlot"><svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none" role="img" aria-label="' + esc(name) + '">' + inner + "</svg></div>";

  function chart([name, unit, read, limit]) {
    const sides = Object.entries(shown),
      drawn = sides.map(([s, data]) => [s, points(data.rows, read)]).filter(([, line]) => line.length);
    if (!drawn.length) return "";
    const top = limit || Math.max(1, ...drawn.flatMap(([, line]) => line.map(([, y]) => y)));
    const text = drawn.map(([s, line]) => {
      const values = line.map(([, y]) => y),
        [low, mean, high] = [Math.min(...values), average(values), Math.max(...values)];
      return '<span style="color:' + ink[s] + '">' + (sides.length > 1 ? s.toUpperCase() + " " : "") +
        "<strong>" + value(mean, unit) + "</strong>" + (sides.length > 1 ? "" : "<small>" + f(low, digits(low)) + " – " + f(high, digits(high)) + "</small>") + "</span>";
    }).join("");
    return (
      '<div class="rtTile" data-chart="' + esc(name) + '"><div class="rtHead"><b>' + name + "</b><i>" + text + "</i><output></output></div>" +
      plot(name, drawn.map(([s, line]) => curve(line, 0, top, ink[s])).join("")) + "</div>"
    );
  }
  function tiles(charts) {
    const found = charts.map(chart).filter(Boolean);
    return found.length ? '<div class="rtTiles" style="--columns:' + Math.min(3, found.length) + '">' + found.join("") + "</div>" : "";
  }

  function requestPanel() {
    const sides = Object.entries(shown),
      name = (s) => (sides.length > 1 ? '<b style="color:' + ink[s] + '">' + s.toUpperCase() + "</b>" : ""),
      timed = sides.filter(([, data]) => data.load.requests?.seconds),
      longest = Math.max(...timed.map(([, data]) => data.load.requests.seconds.e2e));
    const bars = timed.map(([s, data]) => {
      const t = data.load.requests.seconds;
      return '<div class="rtPhases">' + name(s) + '<div style="width:' + f((100 * t.e2e) / longest, 1) + '%">' +
        Object.entries(PHASES).map(([k, [title, color]]) =>
          '<span title="' + title + " " + f(t[k], 2) + ' s" style="flex:' + Math.max(0, t[k]) + ";background:" + color + '"></span>').join("") + "</div></div>" +
        '<p class="rtKey">' + Object.entries(PHASES).map(([k, [title, color]]) =>
          '<span><i style="background:' + color + '"></i>' + title + " <strong>" + f(t[k], 2) + " s</strong></span>").join("") +
        "<span>合计 <strong>" + f(t.e2e, 2) + " s</strong></span></p>";
    }).join("");
    const facts = FACTS.map(([title, note, read]) => {
      const found = sides.map(([s, data]) => [s, read(data.load)]).filter(([, text]) => text);
      return found.length
        ? "<div><h4>" + title + "<small>" + note + "</small></h4>" + found.map(([s, text]) => "<p>" + name(s) + " " + text + "</p>").join("") + "</div>"
        : "";
    }).join("");
    return (bars ? "<div><h3>一个请求的时间花在哪<small>完成的请求取平均</small></h3>" + bars + "</div>" : "") +
      (facts ? '<div class="rtFacts">' + facts + "</div>" : "");
  }

  // All cards share one chart, so a card that behaves differently stands out.
  function cardPanel() {
    const sides = Object.entries(shown).filter(([, data]) => data.cards.length);
    if (!sides.length) return "";
    if (!sides.some(([s]) => s === side)) side = sides[sides.length - 1][0];
    const data = shown[side],
      columns = Object.entries(CARD).filter(([key]) => data.cards.some((c) => c[key]));
    if (!columns.some(([key]) => key === metric)) metric = columns[0][0];
    const [name, unit, , limit] = CARD[metric],
      series = data.cards.map((c) => points(data.rows, (r) => r.cards?.[c.node]?.[metric])),
      all = series.flat().map(([, y]) => y),
      cap = Math.max(0, ...data.cards.map((c) => limit?.(c) || 0)),
      high = Math.max(cap, ...all),
      // Clocks and temperatures only differ in their upper part.
      low = ["mhz", "mem_mhz", "junction_c", "mem_c"].includes(metric) ? Math.min(...all) * 0.9 : 0,
      limited = data.cards.some((c) => c.throttle);
    return (
      '<h3>每张卡<small>点表头换曲线，橙色表示和其他卡明显不同</small>' +
      (sides.length > 1
        ? '<span class="seg ml" id="rtSide">' + sides.map(([s]) => '<button type="button" data-side="' + s + '" aria-pressed="' + (s === side) + '">' + s.toUpperCase() + "</button>").join("") + "</span>"
        : "") + "</h3>" +
      '<div class="rtBig"><span class="rtScale"><b>' + name + "</b>" + value(high, unit) + "</span>" +
      plot(name, (cap ? '<path class="rtLimit" vector-effect="non-scaling-stroke" d="M0 ' + f(height(cap, low, high), 1) + "H" + W + '"/>' : "") +
        series.map((line, i) => curve(line, low, high, lines[i % lines.length], data.cards[i].node)).join("")) +
      '<span class="rtScale low">' + value(low, unit) + (cap ? "　虚线是上限 " + f(cap, 0) + unit : "") + "</span></div>" +
      '<table class="rtCards"><thead><tr><th>卡</th>' +
      columns.map(([key, [title, u]]) => '<th><button type="button" data-metric="' + key + '" aria-pressed="' + (key === metric) + '">' + title + "<small>" + u + "</small></button></th>").join("") +
      (limited ? "<th>频率受限</th>" : "") + "</tr></thead><tbody>" +
      data.cards.map((c, i) =>
        '<tr data-node="' + esc(c.node) + '"><th><i style="background:' + lines[i % lines.length] + '"></i>' + esc(c.node.replace("renderD", "")) +
        (c.link[1] ? "<small" + (c.odd.includes("link") ? ' class="rtOdd"' : "") + ' title="链路 ' + c.link[0] + ' GT/s">x' + c.link[1] + " " + (GENERATION[c.link[0]] || c.link[0] + " GT/s") + "</small>" : "") + "</th>" +
        columns.map(([key, [, u, part]]) => {
          const v = c[key];
          if (!v) return "<td>—</td>";
          return '<td class="' + (c.odd.includes(key) ? "rtOdd" : "") + (key === metric ? " rtNow" : "") + '" title="最低 ' + value(v.min, u) + "，平均 " + value(v.avg, u) + "，最高 " + value(v.max, u) + '"><i>' +
            f(v[part], digits(v[part])) + (key === "power_w" && c.cap_w ? " / " + f(c.cap_w, 0) : "") + "</i>" + (key === metric ? "<output></output>" : "") + "</td>";
        }).join("") +
        (limited
          ? "<td>" + (Object.entries(c.throttle || {}).filter(([, x]) => x >= 0.005).map(([k, x]) => THROTTLE[k] + " " + f(100 * x, 0) + "%").join(" · ") || "无") + "</td>"
          : "") + "</tr>").join("") +
      "</tbody></table>"
    );
  }
  const VIEWS = { service: ["服务", () => tiles(SERVICE)], cards: ["显卡", cardPanel], requests: ["请求", requestPanel],
    host: ["主机", () => tiles(HOST) && '<p class="rtAside">整台机器的情况，包括其他人的程序</p>' + tiles(HOST)] };
  function draw(focus) {
    const views = Object.entries(VIEWS).map(([id, [name, make]]) => [id, name, make()]).filter(([, , html]) => html);
    if (!views.some(([id]) => id === view)) view = views[0][0];
    document.getElementById("rtBody").innerHTML =
      '<nav class="seg" aria-label="运行状态">' + views.map(([id, name]) =>
        '<button type="button" data-view="' + id + '" aria-pressed="' + (id === view) + '">' + name + "</button>").join("") + "</nav>" +
      '<div class="rtPane" data-pane="' + view + '">' + views.find(([id]) => id === view)[2] + "</div>";
    if (focus) document.querySelector(focus)?.focus();
  }

  function render(runtime, differences = []) {
    const sides = present(runtime),
      several = sides.length > 1,
      mark = (s) => (several ? s.toUpperCase() + "：" : "");
    shown = Object.fromEntries(sides);
    seconds = Math.max(1, ...sides.flatMap(([, data]) => data.rows.map((r) => r.s)));
    const notes = [
      ...(differences.length
        ? ["两次运行的实际负载不同（" + differences.map((x) => reasons[x] || x).join("；") + "），不能当作重复测试"]
        : []),
      ...sides.flatMap(([s, data]) => data.notes.map((x) => mark(s) + x)),
      ...sides.filter(([, data]) => data.source === "log").map(([s]) => mark(s) + "数据来自 vLLM 日志，每 10 秒一次，没有速度、显卡和主机的曲线"),
    ];
    document.getElementById("canvas").innerHTML = '<div class="runtime"><div id="rtBody"></div></div>';
    draw();
    const rows = SUMMARY.map(([name, read]) => {
      const found = sides.map(([s, data]) => [s, read(data.load)]).filter(([, text]) => text);
      return found.length ? "<div><dt>" + name + "</dt><dd>" + found.map(([s, text]) => mark(s) + text).join("<br>") + "</dd></div>" : "";
    }).join("");
    return {
      seconds: f(seconds, 0),
      side: '<div class="eyebrow">整个计时轮</div><h2>运行状态</h2><dl>' + rows + "</dl>" +
        (notes.length
          ? '<h3 class="rtNotesTitle">需要注意</h3><ul class="rtNotes">' + notes.map((x) => "<li>" + esc(x) + "</li>").join("") + "</ul>"
          : "<p>没有发现排队、降频或链路异常。</p>"),
    };
  }

  document.addEventListener("click", (e) => {
    const button = e.target.closest(".runtime button");
    if (button?.dataset.metric) {
      metric = button.dataset.metric;
      draw('[data-metric="' + metric + '"]');
    } else if (button?.dataset.side) {
      side = button.dataset.side;
      draw('#rtSide [data-side="' + side + '"]');
    } else if (button?.dataset.view) {
      view = button.dataset.view;
      draw('[data-view="' + view + '"]');
    }
  });

  // One moment is read from every curve at once.
  document.addEventListener("pointermove", (e) => {
    const box = document.querySelector(".runtime"),
      area = e.target.closest?.(".rtPlot"),
      row = e.target.closest?.(".rtCards tr[data-node]");
    if (!box) return;
    for (const el of box.querySelectorAll(".rtBig polyline")) el.classList.toggle("faint", !!row && el.dataset.node !== row.dataset.node);
    box.classList.toggle("reading", !!area);
    if (!area) return;
    const frame = area.getBoundingClientRect(),
      part = Math.min(1, Math.max(0, (e.clientX - frame.left) / frame.width)),
      moment = part * seconds;
    box.style.setProperty("--at", 100 * part + "%");
    const near = (rows) => rows.reduce((a, b) => (Math.abs(b.s - moment) < Math.abs(a.s - moment) ? b : a));
    const now = Object.fromEntries(Object.entries(shown).map(([s, data]) => [s, near(data.rows)])),
      several = Object.keys(now).length > 1;
    for (const el of box.querySelectorAll("[data-chart]")) {
      const [, unit, read] = [...SERVICE, ...HOST].find(([name]) => name === el.dataset.chart);
      el.querySelector("output").textContent = "第 " + f(moment, 0) + " 秒　" +
        Object.entries(now).map(([s, r]) => (several ? s.toUpperCase() + " " : "") + value(read(r), unit)).join("  ");
    }
    for (const el of box.querySelectorAll(".rtCards tr[data-node]")) {
      const output = el.querySelector("output");
      if (output) output.textContent = value(now[side]?.cards?.[el.dataset.node]?.[metric], "");
    }
  });
  return { render, has: (runtime) => present(runtime).length > 0 };
})();
