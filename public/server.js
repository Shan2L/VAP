// Labels, details and selection of the 3D server; scene.js draws the machine itself.
const serverView = (() => {
  const box = document.getElementById("server");
  const GiB = 2 ** 30,
    HOME = { yaw: 0.3, pitch: 0.66 },
    // Room for the labels above, below and beside the machine.
    ROOM = [66, 40, 8],
    BOARD = [-12.6, 12.6, -7.4, 6.2],
    CARD = { height: 2.55, front: 0.9, back: 5.6 };
  let data = null,
    tests = null,
    hostName = "",
    view = { ...HOME },
    ready = false,
    broken = false,
    scene = null,
    model = null,
    active = "",
    asked = 0,
    stage,
    labels,
    tip;
  const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const esc = (x) =>
    String(x).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const n = (x, digits = 0) => (Number.isFinite(x) ? x.toFixed(digits) : "—");
  const short = (node) => node.replace("renderD", "");
  const nodeOf = (c) => c.path.split("/").pop();
  const bytes = (x) => (x >= 1e12 ? n(x / 1e12, 1) + " TB" : n(x / 1e9) + " GB");
  const gib = (x) => (x == null ? "容量未知" : Math.round(x / GiB) + " GiB");
  const best = (values) => (values.length ? Math.max(...values) : undefined);

  // A card number can move to another slot, so the PCI address has to agree.
  function measured(card) {
    const found = tests?.cards[nodeOf(card)];
    return found && (!card.pci || card.pci === found.pci) ? found : null;
  }
  const dram = (cpu, memory) => tests?.dram.find((x) => x[0] === cpu && x[1] === memory)?.[2];
  const slowMemory = (id) => (tests?.slow_memory || []).filter((f) => f.nodes[0].endsWith(" " + id));
  const LINKS = ["link", "link_errors", "copy", "host_link", "peer_bandwidth", "peer_latency"];

  function build() {
    const anyTested = Boolean(
      tests && (Object.keys(tests.cards || {}).length || tests.dram?.length || tests.disk),
    );
    const rate = (speed, unit, digits = 0) =>
      Number.isFinite(speed)
        ? "<span>" + n(speed, digits) + " " + unit + "</span>"
        : anyTested
          ? '<span class="none">未测</span>'
          : "";
    const items = [],
      links = [],
      marks = [],
      nodes = data.host.nodes.length ? data.host.nodes : [{ id: 0 }],
      count = nodes.length,
      cell = 25 / count,
      scale = Math.min(1, cell / 11);
    const item = (part, kind, x, z, w, d, h, more = {}) => items.push({ part, kind, x, z, w, d, h, ...more });
    const cpuX = nodes.map((_, i) => (count === 2 ? (i ? 4.7 : -4.7) : (i + 0.65) * cell - 12.5)),
      side = nodes.map((_, i) => (count === 2 && i ? 1 : -1)),
      index = (id) => Math.max(0, nodes.findIndex((x) => x.id === id));

    nodes.forEach((node, i) => {
      const x = cpuX[i],
        half = 1.5 * scale,
        far = side[i];
      item("cpu" + node.id, "cpu", x, -2.9, 3.35 * scale, 3 * scale, 0.45 * scale, { scale, text: engraving(node.id) });
      const start = 3.5 * scale;
      item("dram" + node.id, "memory", x + far * (start + scale), -2.9, 2.3 * scale, 3.3 * scale, 1.2 * scale, { scale });
      const local = dram(node.id, node.id),
        slow = slowMemory(node.id);
      links.push({
        id: "dram" + node.id, speed: [local, local], slow: slow.length,
        path: [[x + far * half * 1.1, -2.9], [x + far * (start - 0.1), -2.9]],
      });
      marks.push({
        id: "dram" + node.id, part: "dram" + node.id, at: [x + far * (start + scale), 0, -4.5], place: "below",
        cls: slow.length ? "slow" : "",
        html: "<b>主存 " + gib(node.memory) + "</b>" + rate(local, "GB/s"),
      });
      const next = nodes[i + 1];
      if (next) {
        const across = [dram(node.id, next.id), dram(next.id, node.id)],
          to = cpuX[i + 1],
          path = count === 2
            ? [[x + 1.7, -2.9], [to - 1.7, -2.9]]
            : [[x, -4.4 * scale], [x, -4.9], [to, -4.9], [to, -4.4 * scale]];
        links.push({ id: "across" + i, speed: across, path });
        marks.push({
          id: "across" + i, part: "cpu" + node.id, at: [(x + to) / 2, 0, count === 2 ? -2.9 : -4.9], place: "middle",
          html: "<b>CPU 互访</b>" + rate(best(across.filter(Number.isFinite)), "GB/s"),
        });
      }
    });

    const cards = [...data.cards].sort(
        (a, b) => index(a.numa) - index(b.numa) || String(a.pci).localeCompare(String(b.pci)),
      ),
      groups = nodes.map((_, i) => cards.filter((c) => index(c.numa) === i)),
      gap = 1.1 * (groups.filter((g) => g.length).length - 1),
      pitch = Math.min(3.1, (24.4 - gap) / Math.max(1, cards.length));
    let left = -(cards.length * pitch + gap) / 2;
    groups.forEach((group, i) => {
      const placed = group.map((card, k) => ({ card, x: left + (k + 0.5) * pitch }));
      if (group.length) left += group.length * pitch + 1.1;
      // Far cards turn first, so no two traces cross.
      const lanes = [...placed].sort((a, b) => Math.abs(b.x - cpuX[i]) - Math.abs(a.x - cpuX[i]));
      placed.forEach(({ card, x }, k) => {
        const node = nodeOf(card),
          seen = measured(card),
          id = String(nodes[i].id),
          to = seen?.to[id] ?? best(Object.values(seen?.to || {})),
          from = seen?.from[id] ?? best(Object.values(seen?.from || {})),
          faults = seen?.faults || [],
          slow = faults.some((f) => LINKS.includes(f.kind)),
          chosen = data.selected.includes(card.path),
          state = card.state === "空闲" ? (chosen ? "chosen" : "free") : "busy",
          lane = -1.15 + (1.5 * (lanes.findIndex((p) => p.card === card) + 0.5)) / group.length,
          exit = cpuX[i] + ((k + 0.5) / group.length - 0.5) * 2.6 * scale;
        item("gpu" + node, "gpu", x, (CARD.front + CARD.back) / 2, Math.min(0.95, pitch * 0.45), CARD.back - CARD.front, CARD.height, {
          state, work: card.util || 0,
          text: (card.name || seen?.name || card.gfx || "").replace(/^AMD |\bGraphics\b|Dual Slot/g, "").trim(),
        });
        links.push({ id: "link" + node, speed: [to, from], slow, path: [[exit, -1.5], [exit, lane], [x, lane], [x, CARD.front]] });
        marks.push({
          id: "rate" + node, part: "gpu" + node, at: [x, 0, CARD.front - 0.1], place: "middle",
          cls: "pair" + (slow ? " slow" : !seen && !anyTested ? " quiet" : ""),
          html: seen ? "<span>↑ " + n(to) + "</span><span>↓ " + n(from) + "</span>" : anyTested ? "<span>未测</span>" : "",
        });
        marks.push({
          id: "gpu" + node, part: "gpu" + node, at: [x, CARD.height, CARD.back], place: "above", cls: "card " + state + (faults.length ? " faulty" : ""),
          card, chosen,
          html: "<b>" + esc(short(node)) + (faults.length ? "<i>!</i>" : "") + "</b><span>" + gib(card.total) + (card.ecc ? " ECC" : "") + "</span>" +
            (seen?.peak.bf16 ? "<span>" + n(seen.peak.bf16) + " T</span>" : anyTested ? "<span>未测</span>" : ""),
        });
      });
    });

    const found = tests?.disk,
      stores = data.host.disks.slice(0, 6).map((d) => ({ ...d, id: "disk" + d.name, title: d.name + " " + bytes(d.size), read: found?.drives.includes(d.name) ? found : null }));
    if (found && !stores.some((d) => d.read))
      stores.unshift({ id: "disknet", name: found.source, title: "模型目录 " + found.fs, read: found, away: true, numa: null });
    nodes.forEach((node, i) => {
      const own = stores.filter((d) => index(d.numa) === i),
        step = Math.min(4.6, (cell - 1) / Math.max(1, own.length));
      own.forEach((d, k) => {
        // Away from the memory, whose label hangs in front of it.
        const x = cpuX[i] - side[i] * k * step,
          wide = Math.min(2.4, step * 0.7),
          z = d.away ? -8.9 : -6.35;
        if (d.away) item(d.id, "storage", x, z, 3.3, 1.8, 1.2);
        else item(d.id, "disk", x, z, wide, 1.7, 0.55, { live: !!d.read, text: [[d.name, 84, "700"], [bytes(d.size), 60]] });
        links.push({ id: d.id, speed: [d.read?.gb_s], path: [[x, z + (d.away ? 0.9 : 0.8)], [x, -5.05], [cpuX[i], -5.05], [cpuX[i], -4.45]] });
        marks.push({
          id: d.id, part: d.id, at: [x, d.away ? -0.5 : 0, z - 0.95], place: "below",
          html: "<b>" + esc(d.title) + "</b>" + rate(d.read?.gb_s, "GB/s", d.read?.gb_s < 1 ? 2 : 1),
        });
      });
    });
    scene = { items, links, marks, stores, nodes };
    box.querySelector(".svLegend .fault").hidden = !links.some((l) => l.slow);
    const known = cards.some((card) => Object.keys(measured(card)?.to || {}).length);
    stage.querySelector(".svHint").hidden = !tests || known;
    model?.set({ board: BOARD, items, links, name: data.host.name || hostName });
  }
  // What is printed on the lid: vendor, model, which socket.
  function engraving(id) {
    const name = data.host.cpu.replace(/\((R|TM)\)|\d+-Core|Processor|CPU|@.*/g, " ").trim().split(/\s+/),
      brand = name.slice(0, 2).join(" ");
    return [[brand, 78, "700"], [name.slice(2).join(" ").slice(0, 16), 92, "700"], ["CPU " + id, 54]].filter(([text]) => text);
  }

  function draw() {
    if (!scene || !model || box.hidden || !stage.clientWidth) return;
    model.size(stage.clientWidth, stage.clientHeight);
    model.look(view, ROOM);
    place();
    light();
    if (calm()) model.render(performance.now(), true);
  }

  // Labels stay in the page while the scene turns, so the focus is kept.
  function place() {
    const old = new Map([...labels.children].map((el) => [el.dataset.id, el]));
    for (const mark of scene.marks) {
      let el = old.get(mark.id);
      old.delete(mark.id);
      if (!el) {
        el = document.createElement(mark.card ? "button" : "div");
        el.dataset.id = mark.id;
        if (mark.card) el.type = "button";
        labels.append(el);
      }
      el.dataset.part = mark.part;
      el.className = "svMark " + mark.place + " " + (mark.cls || "");
      if (el.source !== mark.html) el.innerHTML = el.source = mark.html;
      if (mark.card) {
        el.setAttribute("aria-pressed", mark.chosen);
        el.setAttribute("aria-disabled", mark.card.state !== "空闲");
        el.setAttribute("aria-label", nodeOf(mark.card) + "，" + mark.card.state + (mark.chosen ? "，已选" : ""));
      }
      const [x, y] = model.project(mark.at);
      el.style.left = x.toFixed(1) + "px";
      el.style.top = y.toFixed(1) + "px";
      el.style.visibility = ready ? "" : "hidden";
    }
    for (const el of old.values()) el.remove();
  }

  // Lit part: a lamp on it, its label, and for a card the paths to the other cards.
  function light() {
    for (const el of stage.querySelectorAll(".lit")) el.classList.remove("lit");
    const peers = [],
      cards = scene.marks.filter((m) => m.card),
      own = cards.find((m) => m.part === active);
    stage.classList.toggle("peers", !!own && (Object.keys(tests?.copies || {}).length || tests?.no_direct?.length) > 0);
    for (const m of cards) {
      const el = labels.querySelector('[data-id="rate' + CSS.escape(nodeOf(m.card)) + '"]'),
        base = scene.marks.find((x) => x.id === el.dataset.id);
      let text = base.html;
      if (own && m !== own) {
        const a = nodeOf(own.card),
          b = nodeOf(m.card),
          speed = measured(own.card) && measured(m.card) ? tests.copies[a + ">" + b] : null;
        if (speed) {
          text = '<span class="peer">' + n(speed) + "</span>";
          peers.push({ from: own.at[0], to: m.at[0], speed });
        } else if (tests?.no_direct?.includes(a + ">" + b)) text = '<span class="none">不能直连</span>';
      }
      if (el.source !== text) el.innerHTML = el.source = text;
    }
    model.light(active, peers);
    if (active)
      for (const el of stage.querySelectorAll('[data-part="' + CSS.escape(active) + '"]')) el.classList.add("lit");
  }

  const line = (name, value) => (value ? "<dt>" + name + "</dt><dd>" + value + "</dd>" : "");
  const speeds = (value, digits = 0) => (Number.isFinite(value) ? n(value, digits) + " GB/s" : "未测");
  function detail(part) {
    const host = data.host,
      kind = /^(gpu|cpu|dram|disk)(.*)$/.exec(part);
    if (!kind) return "";
    const id = kind[2];
    if (kind[1] === "gpu") {
      const card = data.cards.find((c) => nodeOf(c) === id),
        seen = measured(card),
        peaks = Object.entries(seen?.peak || {}).map(([k, v]) => k.toUpperCase() + " " + n(v)).join(" · ");
      return "<strong>" + esc(id) + "<em>" + card.state + "</em></strong>" +
        (seen?.faults.length ? '<p class="bad">' + esc(seen.faults[0].text) + (seen.faults.length > 1 ? "，另有 " + (seen.faults.length - 1) + " 项" : "") + "</p>" : "") +
        "<dl>" + line("型号", esc(card.name || seen?.name || "")) + line("架构", card.gfx ? esc(card.gfx) + " · " + card.cu + " 个计算单元" : "") +
        line("显存", card.total ? n(card.used / GiB, 1) + " / " + gib(card.total) + " 已用" : "") +
        // Radeon keeps the check bits in the memory itself, one part in sixteen.
        line("ECC", card.ecc ? "已开启" + (/^gfx9/.test(card.gfx) ? "" : "，标称 " + gib((card.total * 16) / 15) + "，其中 " + gib(card.total / 15) + " 存校验数据") : "") +
        line("显存带宽", speeds(seen?.vram_gb_s)) + line("算力 T/s", peaks || "未测") +
        line("CPU → 卡", speeds(best(Object.values(seen?.to || {})), 1)) + line("卡 → CPU", speeds(best(Object.values(seen?.from || {})), 1)) +
        line("位置", esc(card.pci || "") + (card.numa == null ? "" : " · CPU " + card.numa)) + line("测于", esc(seen?.measured || "")) + "</dl>";
    }
    const node = scene.nodes.find((x) => String(x.id) === id);
    if (kind[1] === "cpu")
      return "<strong>CPU " + esc(id) + "</strong><dl>" + line("型号", esc(host.cpu)) + line("线程", node.threads) +
        line("读写自己的主存", speeds(dram(node.id, node.id))) +
        scene.nodes.filter((x) => x !== node).map((x) => line("访问主存 " + x.id, speeds(dram(node.id, x.id)))).join("") + "</dl>";
    if (kind[1] === "dram")
      return "<strong>主存 " + esc(id) + "</strong>" + slowMemory(node.id).map((f) => '<p class="bad">' + esc(f.text) + "</p>").join("") +
        "<dl>" + line("容量", gib(node.memory)) + line("整机可用", host.available ? gib(host.available) : "") +
        scene.nodes.map((x) => line("CPU " + x.id + " 访问", speeds(dram(x.id, node.id)))).join("") + "</dl>";
    const d = scene.stores.find((x) => x.id === part);
    return "<strong>" + esc(d.away ? "模型目录" : d.name) + "</strong><dl>" + line("型号", esc(d.model || "")) + line("容量", d.size ? bytes(d.size) : "") +
      line("来源", d.read ? esc(d.read.source + " · " + d.read.fs) : "") + line("顺序读 8 路", d.read ? speeds(d.read.gb_s, 2) : "未测") +
      line("顺序读 1 路", d.read ? speeds(d.read.one_gb_s, 2) : "") + "</dl>" +
      (d.read ? "" : "<p>只测模型目录所在的磁盘。</p>");
  }

  function show(part, x, y) {
    if (part !== active) {
      active = part;
      light();
      tip.classList.toggle("wide", part.startsWith("gpu"));
      tip.innerHTML = part ? detail(part) : "";
    }
    tip.hidden = !tip.innerHTML;
    if (tip.hidden) return;
    const w = stage.clientWidth,
      h = stage.clientHeight;
    if (part.startsWith("gpu")) {
      // Below the cards, so the speeds to the other cards stay visible.
      tip.style.left = Math.max(4, Math.min(w - tip.offsetWidth - 4, x - tip.offsetWidth / 2)) + "px";
      tip.style.top = Math.max(4, h - tip.offsetHeight - 4) + "px";
      return;
    }
    tip.style.left = Math.max(4, x + 16 + tip.offsetWidth < w ? x + 16 : x - 16 - tip.offsetWidth) + "px";
    tip.style.top = Math.max(4, Math.min(h - tip.offsetHeight - 4, y - tip.offsetHeight / 3)) + "px";
  }

  function prepare() {
    box.innerHTML =
      '<div class="svScroll"><div class="svStage"><canvas aria-hidden="true"></canvas><div class="svLabels"></div><div class="svTip" role="status" hidden></div><div class="svHint" hidden><span>尚未建立本机互联与算力实测基线</span><button type="button" class="svGoReport">打开测试报告</button></div></div></div>' +
      '<div class="svLegend"><span class="chosen">已选</span><span class="free">空闲</span><span class="busy">占用</span><span class="fault" hidden>链路异常</span>' +
      "<small>连线上是实测带宽 GB/s，光点越快带宽越大。↑ 写到卡，↓ 读回。T 是 BF16 峰值算力。悬停看明细和卡间带宽，拖动转视角。</small></div>";
    stage = box.querySelector(".svStage");
    stage.querySelector(".svGoReport").onclick = () =>
      document.querySelector('#machineView [data-view="report"]')?.click();
    labels = stage.querySelector(".svLabels");
    tip = stage.querySelector(".svTip");
    let drag = null;
    const under = (e) => {
      const frame = stage.getBoundingClientRect();
      return e.target.closest("[data-part]")?.dataset.part || model?.pick(e.clientX - frame.left, e.clientY - frame.top) || "";
    };
    stage.onpointerdown = (e) => {
      if (e.button || e.target.closest("button")) return;
      drag = { x: e.clientX, y: e.clientY, ...view, moved: false, part: under(e) };
    };
    stage.onpointermove = (e) => {
      const frame = stage.getBoundingClientRect();
      if (drag && (drag.moved || Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 4)) {
        if (!drag.moved) stage.setPointerCapture(e.pointerId);
        drag.moved = true;
        view.yaw = Math.max(-0.75, Math.min(0.75, drag.yaw - (e.clientX - drag.x) / 380));
        view.pitch = Math.max(0.3, Math.min(1.25, drag.pitch + (e.clientY - drag.y) / 320));
        show("", 0, 0);
        draw();
      } else {
        const part = under(e);
        stage.style.cursor = part.startsWith("gpu") ? "pointer" : "";
        show(part, e.clientX - frame.left, e.clientY - frame.top);
      }
    };
    stage.onpointerup = (e) => {
      if (drag && !drag.moved && drag.part?.startsWith("gpu")) toggle(drag.part.slice(3));
      drag = null;
      if (stage.hasPointerCapture(e.pointerId)) stage.releasePointerCapture(e.pointerId);
    };
    stage.onpointercancel = () => (drag = null);
    stage.onpointerleave = () => !drag && show("", 0, 0);
    stage.ondblclick = (e) => {
      if (under(e).startsWith("gpu")) return;
      view = { ...HOME };
      draw();
    };
    labels.onclick = (e) => {
      const button = e.target.closest("button");
      if (button) toggle(button.dataset.part.slice(3));
    };
    labels.addEventListener("focusin", (e) => {
      if (e.target.matches(":focus-visible")) show(e.target.dataset.part, e.target.offsetLeft, e.target.offsetTop + 30);
    });
    labels.addEventListener("focusout", () => show("", 0, 0));
    new ResizeObserver(draw).observe(stage);
    let seen = true,
      drawn = 0;
    new IntersectionObserver(([entry]) => (seen = entry.isIntersecting)).observe(stage);
    const tick = (now) => {
      requestAnimationFrame(tick);
      // 30 pictures a second are enough for moving lights.
      if (!model || !seen || box.hidden || calm() || now - drawn < 30) return;
      drawn = now;
      model.render(now);
    };
    requestAnimationFrame(tick);
    import("/public/scene.js")
      .then((m) => {
        model = m.createScene(stage.querySelector("canvas"));
        build();
        enter();
      })
      .catch(() => {
        // Without WebGL the plain tiles do the job.
        broken = true;
        box.hidden = true;
        document.getElementById("gpus").hidden = false;
      });
  }
  // The tiles own the selection; this view only presses them.
  const toggle = (node) => document.querySelector('#gpus [data-node="' + CSS.escape(node) + '"]')?.click();

  function enter() {
    view = { ...HOME };
    if (!model) return;
    if (calm()) {
      ready = true;
      return draw();
    }
    const begin = performance.now();
    ready = false;
    const step = (now) => {
      const t = Math.min(1, Math.max(0, (now - begin) / 1300)),
        ease = 1 - (1 - t) ** 3;
      ready = t === 1;
      view.yaw = HOME.yaw + 0.45 * (1 - ease);
      view.pitch = HOME.pitch - 0.22 * (1 - ease);
      model.assemble(t);
      draw();
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  async function refresh() {
    const host = hostName,
      turn = ++asked;
    if (!host) return;
    try {
      const res = await fetch("/api/machine/overview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ host }),
      });
      if (!res.ok) return;
      const found = await res.json();
      if (turn !== asked || host !== hostName) return;
      tests = found;
      build();
      draw();
    } catch {
      // The scene stays useful without speeds.
    }
  }

  function update(host, parts, cards, selected) {
    const on = !!(host && parts && cards.length && !broken),
      fresh = on && (box.hidden || host !== hostName);
    box.hidden = !on;
    document.getElementById("gpus").hidden = on;
    if (!on) {
      hostName = "";
      return;
    }
    if (host !== hostName) tests = null;
    hostName = host;
    data = { host: parts, cards, selected };
    if (!stage) prepare();
    build();
    if (fresh) {
      enter();
      refresh();
    } else draw();
  }
  return { update, refresh };
})();
