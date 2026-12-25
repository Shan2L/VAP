// Shares the place of the 3D machine: the hardware test of the selected cards, which needs no image.
const machineTestView = (() => {
  const box = document.getElementById("machineTest");
  let selection = null,
    key = "",
    state = null,
    timer = null,
    tab = "summary",
    view = "machine",
    weights = null;
  const esc = (x) =>
    String(x).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const n = (x, digits = 0) => (Number.isFinite(x) ? x.toFixed(digits) : "—");
  const short = (node) => node.replace("renderD", "");
  const TYPES = [
    ["fp32", "FP32"], ["bf16", "BF16"], ["fp16", "FP16"], ["fp8", "FP8"], ["int8", "INT8"], ["int4", "INT4"],
  ];
  async function call(path) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...selection, weights }),
    });
    const data = await res.json().catch(() => null);
    if (!res.ok || !data) throw Error(data?.message || "请求失败 · HTTP " + res.status);
    return data;
  }

  // The answer to an old selection must not overwrite a newer one.
  async function load(path) {
    const asked = key;
    clearTimeout(timer);
    try {
      const data = await call(path);
      if (asked !== key) return;
      if (state?.running && !data.running) serverView.refresh();
      state = data;
    } catch (e) {
      if (asked !== key) return;
      state = { ...(state || {}), running: false, error: e.message };
    }
    draw();
    mark();
    if (state.running) timer = setTimeout(() => load("/api/machine/status"), 2000);
  }

  const switcher = document.getElementById("machineView");
  switcher.onclick = (e) => {
    const next = e.target.closest("button")?.dataset.view;
    if (!next) return;
    view = next;
    draw();
  };
  function drawSwitch() {
    const badge = document.getElementById("mtBadge"),
      faults = new Set((state?.result?.faults || []).map((x) => x.nodes.join())).size;
    switcher.hidden = !selection;
    document.getElementById("inventory").classList.toggle("reporting", !!selection && view === "report");
    for (const b of switcher.children) b.setAttribute("aria-pressed", String(b.dataset.view === view));
    const text = state?.running && state.here ? "测试中" : faults ? faults + " 处异常" : state?.result ? "正常" : "";
    badge.hidden = !text;
    badge.textContent = text;
    badge.className = faults && !state.running ? "warn" : "";
  }

  function mark() {
    const bad = new Set((state?.result?.faults || []).flatMap((x) => x.nodes));
    for (const el of document.querySelectorAll("#gpus .gpu"))
      el.classList.toggle("faulty", bad.has(el.dataset.node));
  }

  const sorted = (values) => values.filter(Number.isFinite).sort((a, b) => a - b);
  const median = (values) => {
    const all = sorted(values);
    return (all[all.length >> 1] + all[(all.length - 1) >> 1]) / 2;
  };
  const size = (bytes) =>
    bytes >= 2 ** 20 ? bytes / 2 ** 20 + " MiB" : bytes / 1024 + " KiB";

  function grid(head, rows) {
    if (!rows.length) return "";
    return (
      '<div class="mtScroll"><table><thead><tr>' + head.map((h) => "<th>" + h + "</th>").join("") +
      "</tr></thead><tbody>" + rows.join("") + "</tbody></table></div>"
    );
  }
  // The fill shows the share of the best value; far below the usual one turns red.
  const cell = (value, digits, usual, limit, most) =>
    "<td" + (Number.isFinite(value) && value < limit * usual ? ' class="bad"' : "") + '><i style="--p:' +
    (Number.isFinite(value) && most ? ((100 * value) / most).toFixed(1) : 0) + '%"></i><b>' + n(value, digits) + "</b></td>";
  const card = (c, bad) =>
    "<tr" + (bad.has(c.node) ? ' class="faultyRow"' : "") + "><th>" + esc(c.node) + "<small>" + esc(c.pci) + "</small></th>";
  const missing = (r, name) => {
    const why = r.bench.failed[name];
    return '<p class="mtWhen">' + (why ? "这项没有测成：" + esc(why) : "没有这一项的结果，请重新测试。") + "</p>";
  };

  function places(r) {
    const data = r.bench?.transfers;
    if (!data) return null;
    const label = (p) => (p[0] === "C" ? "CPU " + p.slice(1) : short(r.cards[Number(p.slice(1))]?.node || p));
    const pick = (a, b) =>
      data.places.filter((p) => p[0] === a).flatMap((p) =>
        data.places.filter((q) => q[0] === b && q !== p).map((q) => data.gb_s[p][q]));
    return { data, label, pick };
  }

  // One line per card: a slow link also shows up in every copy over it.
  const CAUSES = ["wrong_results", "memory_errors", "link", "link_errors", "peak", "memory", "dram"];
  function faultList(faults) {
    const groups = new Map();
    for (const x of faults) {
      const name = x.nodes.join(" 与 ");
      groups.set(name, [...(groups.get(name) || []), x]);
    }
    const rank = (x) => (CAUSES.indexOf(x.kind) + CAUSES.length + 1) % (CAUSES.length + 1);
    return (
      '<ul class="mtBad">' +
      [...groups.values()].map((all) => {
        const [first, ...rest] = [...all].sort((a, b) => rank(a) - rank(b));
        return "<li>" + esc(first.text) + (rest.length
          ? "<details><summary>同一张卡还有 " + rest.length + " 项偏低</summary>" + rest.map((x) => esc(x.text)).join("<br>") + "</details>"
          : "") + "</li>";
      }).join("") + "</ul>"
    );
  }

  function apart(r) {
    const pairs = r.bench?.transfers?.no_direct || [],
      count = r.cards.length;
    if (!pairs.length) return "";
    const which = pairs.length === count * (count - 1) ? "这几张卡之间" : "其中 " + pairs.length / 2 + " 对卡";
    return '<p class="mtNote">' + which + "不能直接互拷，数据要经过主存中转。这是系统没有开放显卡互访，不是显卡坏了。</p>";
  }

  function strip(name, values, unit, digits, note) {
    const all = sorted(values);
    if (!all.length) return "";
    const usual = median(all),
      top = all[all.length - 1] * 1.04;
    const dots = all.map((v) =>
      '<i style="left:' + ((100 * v) / top).toFixed(1) + '%"' + (v < 0.8 * usual ? ' class="low"' : "") + "></i>").join("");
    const range = all.length > 1 ? "，最低 " + n(all[0], digits) + "，最高 " + n(all[all.length - 1], digits) : "";
    return '<div class="mtStrip" title="' + note + range + '"><span>' + name + '</span><div class="mtTrack">' + dots +
      "</div><b>" + n(usual, digits) + "<small>" + unit + "</small></b></div>";
  }

  function summary(r) {
    const peak = r.bench?.peak_tops || {},
      dram = r.bench?.dram_gb_s || [],
      t = places(r);
    const cards =
      TYPES.map(([id, name]) => strip(name + " 算力", peak[id] || [], id.startsWith("int") ? "TOPS" : "TFLOPS", 0, "每张卡的峰值")).join("") +
      strip("显存带宽", r.cards.map((c) => c.memory_gb_s), "GB/s", 0, "每张卡");
    const paths =
      strip("主存，本地", dram.filter(([a, b]) => a === b).map((x) => x[2]), "GB/s", 0, "CPU 访问自己的主存") +
      strip("主存，跨 CPU", dram.filter(([a, b]) => a !== b).map((x) => x[2]), "GB/s", 0, "CPU 访问另一颗 CPU 的主存") +
      (t
        ? strip("CPU → CPU", t.pick("C", "C"), "GB/s", 0, "跨 CPU 拷贝") +
          strip("CPU → 卡", t.pick("C", "G"), "GB/s", 1, "每条路径") +
          strip("卡 → CPU", t.pick("G", "C"), "GB/s", 1, "每条路径") +
          strip("卡 → 卡", t.pick("G", "G"), "GB/s", 1, "每条路径，不经过 RCCL")
        : "") +
      (r.bench?.disk ? strip("读模型目录", [r.bench.disk.gb_s], "GB/s", 2, "顺序读，8 路") : "");
    const checked = r.cards.filter((c) => c.checked).length;
    return (
      (r.faults.length
        ? faultList(r.faults)
        : '<p class="mtGood">没有发现异常。偶发故障不一定能测出来。</p>') +
      '<div class="mtPair"><section><h4>显卡</h4>' + cards + "</section><section><h4>主存、磁盘和互联</h4>" + paths + "</section></div>" + apart(r) +
      '<p class="mtWhen">一个点是一张卡或一条路径，右边是典型值，橙色点明显偏低。' + checked + " 张卡做了 3000 轮重复计算和约 80% 显存的写读核对，" +
      (r.faults.some((x) => /results|errors/.test(x.kind)) ? "有错误。" : "结果一致。") + "</p>"
    );
  }

  function gpu(r) {
    const bad = new Set(r.faults.flatMap((x) => x.nodes)),
      peak = r.bench?.peak_tops || {},
      known = TYPES.filter(([id]) => peak[id]);
    const without = (r.bench?.unsupported || []).map((id) => id.toUpperCase());
    const memory = median(r.cards.map((x) => x.memory_gb_s));
    const verdict = (c) =>
      c.checked ? (r.faults.some((x) => x.kind === "memory_errors" && x.nodes[0] === c.node) ? "有错" : "通过") : "未测";
    return grid(["卡", ...known.map(([, name]) => name), "显存 GB/s", "显存核对"], r.cards.map((c, i) =>
        card(c, bad) + known.map(([id]) => cell(peak[id][i], 1, median(peak[id]), 0.9, Math.max(...peak[id]))).join("") +
        cell(c.memory_gb_s, 0, memory, 0.9, Math.max(...r.cards.map((x) => x.memory_gb_s))) + "<td>" + verdict(c) + "</td></tr>")) +
      (known.length
        ? '<p class="mtWhen">算力单位 T/s（每秒万亿次，乘和加各算一次）。数据只在寄存器里，用随机数，是硬件能到的上限。' +
          (without.length ? "这种卡没有 " + without.join("、") + " 矩阵指令。" : "") + "</p>"
        : missing(r, "bf16"));
  }

  function links(r) {
    const t = places(r);
    if (!t) return missing(r, "transfer");
    const { data, label } = t,
      best = {};
    for (const a of data.places) for (const b of data.places)
      if (a !== b) (best[a[0] + b[0]] ||= []).push(data.gb_s[a][b]);
    const kind = (a, b) => (a[0] + b[0] === "CC" ? "CC" : "wire");
    const most = {};
    for (const a of data.places) for (const b of data.places)
      if (a !== b) most[kind(a, b)] = Math.max(most[kind(a, b)] || 0, data.gb_s[a][b] || 0);
    const heat = (a, b, column) => {
      const value = data.gb_s[a][b],
        usual = median(best[a[0] + b[0]]),
        share = value / most[kind(a, b)],
        low = a[0] + b[0] !== "CC" && value < 0.7 * usual;
      if (a === b) return '<td class="self" data-c="' + column + '"></td>';
      if (!Number.isFinite(value)) return '<td data-c="' + column + '">—</td>';
      // Healthy links differ little, so only the upper part of the scale is spread out.
      const tone = low ? 0.35 + 0.5 * (1 - value / usual) : 0.12 + 0.6 * Math.max(0, (share - 0.6) / 0.4) ** 1.4;
      return '<td class="' + (low ? "slow" : "ok") + '" data-c="' + column + '" style="--a:' + tone.toFixed(2) + '" title="' + esc(label(a)) + " → " + esc(label(b)) + "：" + n(value, 1) + " GB/s，同类典型值 " + n(usual, 1) + '">' + n(value, 1) + "</td>";
    };
    const pairs =
      '<table class="mtHeat"><thead><tr><th>从 ＼ 到</th>' + data.places.map((p, c) => '<th data-c="' + c + '">' + esc(label(p)) + "</th>").join("") +
      "</tr></thead><tbody>" + data.places.map((a) => "<tr><th>" + esc(label(a)) + "</th>" + data.places.map((b, c) => heat(a, b, c)).join("") + "</tr>").join("") +
      '</tbody></table><div class="mtScale"><span class="slow">明显偏低</span><i></i><span>越亮越快，最快 ' + n(most.wire, 1) + " GB/s</span></div>";
    const failed = ["transfer", "peers"].filter((name) => r.bench.failed[name]).map((name) => missing(r, name)).join("");
    return pairs + apart(r) + failed +
      '<p class="mtWhen">单位 GB/s，每次拷贝 64 MiB，用 TransferBench 1.71.03 单向测量，不经过 RCCL。跨 CPU 的两张卡本来就会慢一些。</p>';
  }

  function sizes(r) {
    const t = places(r);
    if (!t) return missing(r, "transfer");
    const { data, label } = t;
    const paths = Object.entries(data.sweep);
    if (!paths.length) return missing(r, "transfer");
    const W = 940, H = 330, L = 46, B = 30, T = 14, RIGHT = 150;
    const points = paths[0][1].map(([bytes]) => bytes);
    const top = Math.ceil(Math.max(...paths.flatMap(([, line]) => line.map((p) => p[1]))) / 10) * 10;
    const x = (i) => L + ((W - L - RIGHT) * i) / (points.length - 1),
      y = (v) => H - B - ((H - B - T) * v) / top;
    const marks = [0, 1, 2, 3, 4].map((k) => (top * k) / 4);
    const name = (path) => path.split(">").map((p) => esc(label(p))).join(" → ");
    // End labels are pushed apart, else equal speeds hide each other.
    const ends = paths.map(([path, line], k) => ({ path, k, at: y(line[line.length - 1][1]), last: line[line.length - 1][1] })).sort((a, b) => a.at - b.at);
    ends.forEach((e, k) => (e.at = Math.max(e.at, k ? ends[k - 1].at + 19 : T + 4)));
    return (
      '<svg class="mtCurve" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="不同大小的拷贝速度">' +
      marks.map((v) => '<path class="rule" d="M' + L + " " + y(v) + "H" + (W - RIGHT) + '"/><text x="' + (L - 9) + '" y="' + (y(v) + 4) + '" text-anchor="end">' + n(v) + "</text>").join("") +
      points.map((bytes, i) => '<text x="' + x(i) + '" y="' + (H - 8) + '" text-anchor="middle">' + size(bytes) + "</text>").join("") +
      paths.map(([path, line], k) =>
        '<g class="line' + k + '"><path d="M' + line.map(([, v], i) => x(i).toFixed(1) + " " + y(v).toFixed(1)).join("L") + '"/>' +
        line.map(([bytes, v], i) => '<circle cx="' + x(i) + '" cy="' + y(v) + '" r="3.6"><title>' + name(path) + "，" + size(bytes) + "：" + n(v, 1) + " GB/s</title></circle>").join("") + "</g>").join("") +
      ends.map((e) => '<text class="end line' + e.k + '" x="' + (W - RIGHT + 12) + '" y="' + (e.at + 4) + '">' + name(e.path) + "　" + n(e.last, 1) + "</text>").join("") +
      '</svg><p class="mtWhen">单位 GB/s。拷贝越小，固定开销占得越多，所以越慢。</p>'
    );
  }

  function host(r) {
    const speeds = r.bench?.dram_gb_s || [],
      found = r.bench?.disk,
      most = Math.max(...speeds.map((x) => x[2]));
    const tile = (title, value, digits, share, note) =>
      '<div class="mtTile" title="' + esc(note) + '"><span>' + title + "</span><b>" + n(value, digits) + '<small>GB/s</small></b><div class="mtTrack"><u style="width:' + (100 * share).toFixed(1) + '%"></u></div></div>';
    const dram = speeds.length
      ? '<div class="mtTiles">' + speeds.map(([cpu, node, v]) => tile("CPU " + cpu + " → 主存 " + node, v, 0, v / most, cpu === node ? "访问自己的主存" : "访问另一颗 CPU 的主存")).join("") + "</div>"
      : missing(r, "dram");
    const disk = found
      ? '<div class="mtTiles">' + tile("8 路顺序读", found.gb_s, 2, found.gb_s / Math.max(found.gb_s, found.one_gb_s), "8 路") + tile("1 路顺序读", found.one_gb_s, 2, found.one_gb_s / Math.max(found.gb_s, found.one_gb_s), "1 路") +
        '</div><p class="mtWhen">' + esc(found.drives.join("、") || found.source) + "，" + esc(found.fs) + "。只读最大的权重文件，绕过这台机器的文件缓存。</p>"
      : '<p class="mtWhen">' + (r.bench?.failed?.disk ? "这项没有测成：" + esc(r.bench.failed.disk) : "选好模型后重新测试，会读一遍权重文件。") + "</p>";
    return "<h4>主存带宽</h4>" + dram + "<h4>读取模型目录</h4>" + disk;
  }

  const TABS = { summary: ["摘要", summary], gpu: ["GPU", gpu], links: ["互联", links], sizes: ["拷贝大小", sizes], host: ["主存和磁盘", host] };

  function draw() {
    if (!box) return;
    drawSwitch();
    box.hidden = !selection;
    if (!selection) return;
    const r = state?.result,
      busy = state?.running,
      here = busy && state.here,
      count = selection.devices.length;
    let note = "测 GPU、主存、磁盘和互联。用自带的工具，不需要镜像，也不加载模型。";
    if (here) note = "正在测试，已用 " + n(state.seconds) + " 秒。期间请不要启动实验。";
    else if (busy) note = state.host + " 正在测试，请等它结束。";
    const focused = box.contains(document.activeElement) && document.activeElement.dataset?.tab;
    box.innerHTML =
      '<div class="between">' + (count
        ? '<div class="mtTabs" role="tablist" aria-label="测试结果">' +
          Object.entries(TABS).map(([id, [name]]) =>
            '<button type="button" role="tab" id="mtTab-' + id + '" data-tab="' + id + '" aria-controls="mtPane" aria-selected="' + (id === tab) +
            '" tabindex="' + (id === tab ? 0 : -1) + '">' + name + "</button>").join("") + "</div>"
        : "") +
      '<small title="' + esc(note) + '">' + esc(r && !busy ? "测于 " + r.measured.slice(0, 16) : note) +
      '</small><button type="button" id="mtRun"' + (busy || !count ? " disabled" : "") + ">" +
      (here ? "测试中…" : (r ? "重新测试 " : "测试 ") + count + " 张卡") + "</button></div>" +
      (state?.error ? '<p class="mtBad" role="alert">' + esc(state.error) + "</p>" : "") +
      (count
        ? '<div id="mtPane" role="tabpanel" aria-labelledby="mtTab-' + tab + '">' +
          (r
            ? TABS[tab][1](r)
            : '<p class="mtWhen">' + (busy ? "等待结果…" : "这些卡还没有做过硬件测试。") + "</p>") + "</div>"
        : "");
    document.getElementById("mtRun").onclick = () => load("/api/machine/test");
    const ids = Object.keys(TABS);
    for (const button of box.querySelectorAll("[data-tab]")) {
      const open = (id) => {
        tab = id;
        draw();
        document.getElementById("mtTab-" + id).focus();
      };
      button.onclick = () => open(button.dataset.tab);
      button.onkeydown = (e) => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!step) return;
        e.preventDefault();
        open(ids[(ids.indexOf(tab) + step + ids.length) % ids.length]);
      };
    }
    if (focused) document.getElementById("mtTab-" + tab)?.focus();
  }

  // Pointing at a link lights up both of its ends.
  box?.addEventListener("pointerover", (e) => {
    const at = e.target.closest(".mtHeat td[data-c]");
    for (const el of box.querySelectorAll(".mtHeat .lit")) el.classList.remove("lit");
    if (!at) return;
    at.parentElement.firstElementChild.classList.add("lit");
    box.querySelector('.mtHeat thead [data-c="' + at.dataset.c + '"]').classList.add("lit");
  });

  function update(host, devices, folder) {
    weights = folder;
    const next = JSON.stringify([host, [...devices].sort()]);
    if (next === key) return mark();
    key = next;
    clearTimeout(timer);
    tab = "summary";
    selection = host ? { host, devices } : null;
    state = state?.running ? { running: true, here: state.here, host: state.host, seconds: state.seconds } : null;
    draw();
    mark();
    if (selection && devices.length) load("/api/machine/status");
  }
  const reload = () => selection && load("/api/machine/status");
  return { update, reload };
})();
