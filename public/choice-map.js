// Which configuration to take for every pair of latency limits, with the goal as a point to drag.
(() => {
  const NS = "http://www.w3.org/2000/svg";
  const PAD = { left: 58, right: 10, top: 28, bottom: 46 };
  const el = (name, parent, attrs = {}) => {
    const node = document.createElementNS(NS, name);
    put(node, attrs);
    parent?.append(node);
    return node;
  };
  const put = (node, attrs) => {
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  };
  const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
  // Few round values between two ends of a logarithmic axis.
  function ticks([low, high], count) {
    const raw = (high - low) / count, base = 10 ** Math.floor(Math.log10(raw));
    const step = base * [1, 2, 5, 10].find((k) => k * base >= raw);
    if (high / low < 5) return Array.from({ length: 40 }, (_, i) => +((Math.ceil(low / step) + i) * step).toPrecision(6)).filter((v) => v <= high);
    const out = [];
    for (let ten = 10 ** Math.floor(Math.log10(low)); ten <= high; ten *= 10) for (const k of [1, 2, 5]) if (k * ten >= low && k * ten <= high) out.push(+(k * ten).toPrecision(6));
    return out;
  }
  // From deep blue to the accent.
  const RAMP = [[37, 64, 104], [35, 101, 125], [52, 160, 146]];
  const shade = (t, lift = 0) => {
    const at = clamp(t, 0, 1) * 2, i = Math.min(1, Math.floor(at));
    return "rgb(" + RAMP[i].map((v, k) => Math.round(v + (RAMP[i + 1][k] - v) * (at - i) + lift)).join() + ")";
  };

  // The border of all cells of one region as closed loops of corners.
  function outline(cells, id) {
    const from = new Map();
    const edge = (a, b, c, d) => {
      const key = a + "," + b;
      if (!from.has(key)) from.set(key, []);
      from.get(key).push([c, d]);
    };
    const is = (i, j) => cells[j]?.[i] === id;
    cells.forEach((row, j) =>
      row.forEach((cell, i) => {
        if (cell !== id) return;
        if (!is(i, j - 1)) edge(i, j, i + 1, j);
        if (!is(i + 1, j)) edge(i + 1, j, i + 1, j + 1);
        if (!is(i, j + 1)) edge(i + 1, j + 1, i, j + 1);
        if (!is(i - 1, j)) edge(i, j + 1, i, j);
      }),
    );
    const loops = [];
    while (from.size) {
      const start = from.keys().next().value, loop = [];
      let key = start;
      do {
        const next = from.get(key), to = next.pop();
        if (!next.length) from.delete(key);
        loop.push(key.split(",").map(Number));
        key = to.join();
      } while (key !== start);
      loops.push(loop.filter((p, i) => {
        const a = loop.at(i - 1), b = loop[(i + 1) % loop.length];
        return (a[0] - p[0]) * (b[1] - p[1]) !== (a[1] - p[1]) * (b[0] - p[0]);
      }));
    }
    return loops;
  }
  const round = (points, radius) =>
    points
      .map((p, i) => {
        const toward = (q) => {
          const far = Math.hypot(q[0] - p[0], q[1] - p[1]), r = Math.min(radius, far / 2) / far;
          return (p[0] + (q[0] - p[0]) * r).toFixed(1) + " " + (p[1] + (q[1] - p[1]) * r).toFixed(1);
        };
        return (i ? "L" : "M") + toward(points.at(i - 1)) + "Q" + p.join(" ") + " " + toward(points[(i + 1) % points.length]);
      })
      .join("") + "Z";
  // The largest rectangle of a region, where its name has most room.
  function room(cells, id, wide, tall) {
    const high = new Array(cells[0].length).fill(0);
    let best = { area: 0 };
    cells.forEach((row, j) => {
      row.forEach((cell, i) => (high[i] = cell === id ? high[i] + 1 : 0));
      for (let i = 0; i < high.length; i++) {
        let h = high[i];
        for (let k = i; k < high.length && high[k]; k++) {
          h = Math.min(h, high[k]);
          const w = (k - i + 1) * wide, area = Math.min(w, 260) * Math.min(h * tall, 56) + 0.01 * w * h * tall;
          if (area > best.area) best = { area, w, h: h * tall, i: (i + k + 1) / 2, j: j + 1 - h / 2 };
        }
      }
    });
    return best;
  }

  window.vapMap = (box, on) => {
    const svg = el("svg", null, { role: "group", "aria-label": "不同延迟要求下该选的配置" });
    const defs = el("defs", svg);
    const hatch = el("pattern", defs, { id: "mapHatch", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
    el("path", hatch, { d: "M0 0V7" });
    const plate = el("rect", svg, { class: "plate", rx: 9 }), lines = el("rect", svg, { fill: "url(#mapHatch)", rx: 9 });
    const tiles = el("g", svg), grid = el("g", svg, { class: "axes" }), names = el("g", svg, { class: "names" });
    const never = el("text", svg, { class: "never" });
    never.textContent = "没有配置能做到";
    const titleX = el("text", svg, { class: "name", "text-anchor": "middle" }), titleY = el("text", svg, { class: "name", x: 2, y: 13 });
    const goal = el("g", svg, { class: "goal", tabindex: 0, role: "application", "aria-roledescription": "二维滑块" });
    const reach = el("path", goal, { class: "reach" });
    const flag = (anchor) => {
      const g = el("g", goal, { class: "flag" });
      return { g, plate: el("rect", g, { height: 22, y: -11, rx: 6 }), text: el("text", g, { y: 4, "text-anchor": "middle" }), anchor };
    };
    const flagX = flag("x"), flagY = flag("y");
    const pin = el("g", goal, { class: "pin" });
    for (const [name, r] of [["halo", 15], ["ring", 7.5], ["core", 2.6]]) el("circle", pin, { class: name, r });
    const tip = document.createElement("output");
    tip.className = "mapTip";

    let W = 0, H = 0, map = null, labels = {}, perCard = true, first = null, each = null, lit = null, dragging = false;
    // Where the name of a region may stand, best place first.
    const spots = new Map();
    const cols = () => map.cells[0].length, rows = () => map.cells.length;
    const wide = () => W - PAD.left - PAD.right, tall = () => H - PAD.top - PAD.bottom;
    const part = (v, [low, high]) => Math.log(v / low) / Math.log(high / low);
    const X = (v) => PAD.left + part(v, map.ttft_s) * wide(), Y = (v) => PAD.top + (1 - part(v, map.tpot_ms)) * tall();
    const secs = (v) => (v < 1 ? +v.toFixed(2) : +v.toFixed(1)), millis = (v) => (v < 20 ? Math.round(v * 2) / 2 : Math.round(v));
    // The configuration of the cell in which both limits lie; beyond the end nothing changes.
    function at(a, b) {
      const i = a ? Math.floor(part(a, map.ttft_s) * cols() + 1e-9) : Infinity, j = b ? Math.floor(part(b, map.tpot_ms) * rows() + 1e-9) : Infinity;
      return i < 0 || j < 0 ? -1 : map.cells[Math.min(j, rows() - 1)][Math.min(i, cols() - 1)];
    }

    const of = (id) => map.regions.find((r) => r.id === id);

    function draw() {
      if (!map || W < 260 || H < 150) return;
      if (!svg.isConnected) box.replaceChildren(svg, tip);
      put(svg, { width: W, height: H });
      for (const node of [plate, lines]) put(node, { x: PAD.left, y: PAD.top, width: wide(), height: tall() });
      put(titleX, { x: PAD.left + wide() / 2, y: H - 4 });
      const dx = wide() / cols(), dy = tall() / rows();
      const pixel = ([i, j]) => [+(PAD.left + i * dx).toFixed(1), +(PAD.top + tall() - j * dy).toFixed(1)];
      tiles.replaceChildren();
      names.replaceChildren();
      spots.clear();
      const rates = map.regions.map((r) => r.tok_s), low = Math.min(...rates), high = Math.max(...rates);
      for (const region of map.regions) {
        const id = region.id, t = high > low ? (region.tok_s - low) / (high - low) : 1;
        const g = el("g", tiles, { class: "tile", "data-at": id });
        const paint = el("linearGradient", g, { id: "mapFill" + id, x1: 0, y1: 0, x2: 0.35, y2: 1 });
        el("stop", paint, { offset: 0, "stop-color": shade(t, 14) });
        el("stop", paint, { offset: 1, "stop-color": shade(t, -12) });
        const d = outline(map.cells, id).map((loop) => round(loop.map(pixel), 9)).join("");
        el("path", g, { d, fill: `url(#mapFill${id})`, "fill-rule": "evenodd" });
        const spot = room(map.cells, id, dx, dy);
        const label = el("g", names, { "data-at": id });
        const title = el("text", label, { class: "title", "text-anchor": "middle" }), sub = el("text", label, { "text-anchor": "middle" });
        title.textContent = labels[region.point];
        sub.textContent = "最高 " + region.tok_s.toFixed(0) + " tok/s";
        const width = title.getComputedTextLength() + 16, two = spot.h > 48 && sub.getComputedTextLength() + 12 < spot.w;
        if (spot.w < width || spot.h < 24) label.remove();
        const [x, y] = pixel([spot.i, spot.j]), half = Math.max(width, two ? sub.getComputedTextLength() + 16 : 0) / 2;
        put(title, { y: two ? -3 : 5 });
        put(sub, { y: 16 });
        if (!two) sub.remove();
        const free = Math.max(0, spot.w / 2 - half);
        spots.set(label, { half, y, at: [0, -0.5, 0.5, -1, 1].map((k) => x + k * free) });
      }
      const void_ = room(map.cells, -1, dx, dy);
      never.style.display = void_.w > 110 && void_.h > 24 ? "" : "none";
      if (void_.area) {
        const [x, y] = pixel([void_.i, void_.j]);
        put(never, { x, y: y + 4, "text-anchor": "middle" });
      }
      grid.replaceChildren();
      for (const v of ticks(map.ttft_s, W < 520 ? 4 : 7)) {
        el("path", grid, { d: `M${X(v)} ${PAD.top + tall()}v5` });
        el("text", grid, { x: X(v), y: PAD.top + tall() + 19, "text-anchor": "middle", "data-axis": "x" }).textContent = v;
      }
      for (const v of ticks(map.tpot_ms, H < 260 ? 3 : 5)) {
        el("path", grid, { d: `M${PAD.left} ${Y(v)}h-5` });
        el("text", grid, { x: PAD.left - 10, y: Y(v) + 4, "text-anchor": "end" }).textContent = v;
      }
      place();
      mark();
    }

    function place() {
      if (!map || !svg.isConnected) return;
      const right = PAD.left + wide(), base = PAD.top + tall();
      const x = first ? clamp(X(first), PAD.left, right) : right, y = each ? clamp(Y(each), PAD.top, base) : PAD.top;
      put(reach, { d: `M${PAD.left} ${y}H${x}V${base}` });
      pin.style.transform = `translate(${x}px, ${y}px)`;
      const texts = [first ? "≤ " + +first.toFixed(2) + " s" : "不限", each ? "≤ " + +each.toFixed(1) : "不限"];
      for (const [i, f] of [flagX, flagY].entries()) {
        f.text.textContent = texts[i];
        const w = Math.max(38, f.text.getComputedTextLength() + 16);
        put(f.plate, { width: w, x: -w / 2 });
        const spot = i ? [PAD.left - w / 2 - 6, Math.max(y, PAD.top + 9)] : [clamp(x, PAD.left + w / 2, W - w / 2 - 1), base + 15];
        f.g.style.transform = `translate(${Math.max(w / 2 + 1, spot[0])}px, ${spot[1]}px)`;
      }
      for (const [label, s] of spots) {
        const hit = (at) => (Math.abs(at - x) < s.half + 12 && s.y > y - 32) + (Math.abs(s.y - y) < 22 && at - s.half < x);
        const best = s.at.reduce((a, b) => (hit(b) < hit(a) ? b : a));
        label.style.transform = `translate(${best}px, ${s.y}px)`;
        label.style.opacity = Number(Math.abs(best - x) > s.half + 4 || Math.abs(s.y - y) > 28);
      }
      const id = at(first, each);
      put(goal, { "aria-label": `首 Token ${texts[0]}，每 Token ${texts[1]} ms，${id < 0 ? "没有配置能做到" : labels[of(id).point]}` });
      // A round value under a flag would only be half visible.
      for (const text of grid.querySelectorAll("text")) {
        const x0 = Number(text.getAttribute("x")), y0 = Number(text.getAttribute("y"));
        text.style.opacity = text.dataset.axis === "x" ? Number(Math.abs(x0 - x) > 44) : Number(Math.abs(y0 - 4 - y) > 17);
      }
      for (const tile of tiles.children) tile.classList.toggle("now", Number(tile.dataset.at) === id);
      for (const label of names.children) label.classList.toggle("now", Number(label.dataset.at) === id);
      // The border of the chosen region must not be covered by its neighbours.
      const now = tiles.querySelector(".now");
      if (now && now !== tiles.lastChild) tiles.append(now);
    }
    function mark() {
      for (const tile of tiles.children) tile.classList.toggle("lit", of(Number(tile.dataset.at)).points.includes(lit));
    }

    const spot = (event) => {
      const r = svg.getBoundingClientRect();
      const x = clamp((event.clientX - r.left - PAD.left) / wide(), 0, 1), y = clamp(1 - (event.clientY - r.top - PAD.top) / tall(), 0, 1);
      const value = (t, [low, high]) => low * (high / low) ** t;
      return [secs(value(x, map.ttft_s)), millis(value(y, map.tpot_ms)), event.clientX - r.left, event.clientY - r.top];
    };
    const move = (a, b, live) => {
      if (a === first && b === each && live) return;
      [first, each] = [a, b];
      place();
      on.limits(first, each, live);
    };
    function tell(event) {
      const [a, b, x, y] = spot(event);
      const inside = x >= PAD.left && x <= W - PAD.right && y >= PAD.top && y <= H - PAD.bottom;
      const region = inside ? of(at(a, b)) : null;
      on.hover(region ? region.point : -1);
      tip.hidden = !region || dragging;
      if (tip.hidden) return;
      tip.innerHTML = "<b></b><span></span>";
      tip.firstChild.textContent = labels[region.point];
      const most = region.tok_s.toFixed(0);
      tip.lastChild.textContent = perCard ? "每卡最高 " + most + " tok/s" : "总共最高 " + most + " tok/s";
      const left = x + tip.offsetWidth + 22 > W ? x - tip.offsetWidth - 14 : x + 16;
      tip.style.transform = `translate(${left}px, ${clamp(y - 20, 4, H - tip.offsetHeight - 4)}px)`;
    }
    svg.onpointerdown = (event) => {
      if (event.button || !map) return;
      dragging = true;
      svg.setPointerCapture(event.pointerId);
      svg.classList.add("held");
      goal.focus({ preventScroll: true });
      const [a, b] = spot(event);
      move(a, b, true);
      tell(event);
      event.preventDefault();
    };
    svg.onpointermove = (event) => {
      if (!map) return;
      if (dragging) {
        const [a, b] = spot(event);
        move(a, b, true);
      }
      tell(event);
    };
    svg.onpointerup = svg.onpointercancel = () => {
      if (!dragging) return;
      dragging = false;
      svg.classList.remove("held");
      on.limits(first, each, false);
    };
    svg.onpointerleave = () => {
      tip.hidden = true;
      on.hover(-1);
    };
    goal.onkeydown = (event) => {
      const [x, y] = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key] || [];
      if (x === undefined) return;
      event.preventDefault();
      const by = event.shiftKey ? 10 : 1, end = (v, [low, high]) => clamp(v || high, low, high);
      const a = end(first, map.ttft_s), b = end(each, map.tpot_ms);
      move(x ? Math.max(0.01, secs(a + x * by * (a < 1 ? 0.01 : 0.1))) : first, y ? Math.max(0.5, millis(b + y * by * (b < 20 ? 0.5 : 1))) : each, true);
    };

    return {
      hover(id) {
        if (id === lit) return;
        lit = id;
        mark();
      },
      // The configurations of the region in which the goal lies.
      region: () => (map && of(at(first, each))?.points) || [],
      ready: () => Boolean(map),
      resize() {
        [W, H] = [box.clientWidth, box.clientHeight];
        // After the language had its turn, so that widths are those of the words shown.
        queueMicrotask(draw);
      },
      set(next, { ttft_s, tpot_ms, per_card, names: given, percentile }) {
        [labels, perCard] = [given, per_card];
        if (!dragging) [first, each] = [ttft_s, tpot_ms];
        titleX.textContent = `首 Token 上限（秒，${percentile}）`;
        titleY.textContent = `每 Token 上限（毫秒，${percentile}）`;
        if (next) map = next;
        if (!map) return;
        if (next || !svg.isConnected) this.resize();
        else place();
      },
      clear() {
        map = null;
        svg.remove();
        tip.hidden = true;
      },
    };
  };
})();
