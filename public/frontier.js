// Measured configurations on speed and throughput, with the latency limit as a line to drag.
// Everything moves by the same spring, so a new goal can arrive while the last one still plays.
(() => {
  const NS = "http://www.w3.org/2000/svg";
  const PAD = { left: 54, right: 26, top: 40, bottom: 44 };
  const STIFF = 150, DAMP = 2 * Math.sqrt(STIFF);
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const el = (name, parent, attrs = {}) => {
    const node = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    parent?.append(node);
    return node;
  };
  const put = (node, attrs) => {
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  };
  const step = (max, parts) => {
    const raw = max / parts, base = 10 ** Math.floor(Math.log10(raw));
    return base * [1, 2, 5, 10].find((k) => k * base >= raw);
  };
  const tidy = (v) => String(+v.toFixed(v < 10 ? 1 : 0));

  // A set of numbers that follow their targets without overshoot.
  function spring(values) {
    const now = { ...values }, speed = {}, goal = { ...values };
    let wait = 0;
    return {
      now,
      goal,
      to(next, delay = 0) {
        Object.assign(goal, next);
        wait = delay;
      },
      jump(next = goal) {
        Object.assign(goal, next);
        Object.assign(now, goal);
        for (const key in speed) speed[key] = 0;
        wait = 0;
      },
      move(dt, scale) {
        if (wait > 0) {
          wait -= dt;
          return true;
        }
        let busy = false;
        for (const key in goal) {
          const size = scale[key] || 1, gap = goal[key] - now[key];
          speed[key] = (speed[key] || 0) + (STIFF * gap - DAMP * (speed[key] || 0)) * dt;
          now[key] += speed[key] * dt;
          if (Math.abs(gap) < 0.0006 * size && Math.abs(speed[key]) < 0.006 * size) {
            now[key] = goal[key];
            speed[key] = 0;
          } else busy = true;
        }
        return busy;
      },
    };
  }

  window.vapFrontier = (box, on) => {
    const svg = el("svg", null, { role: "group", "aria-label": "吞吐与每个用户的速度" });
    const defs = el("defs", svg);
    const fade = el("linearGradient", defs, { id: "frontFade", x1: 0, y1: 0, x2: 0, y2: 1 });
    el("stop", fade, { offset: 0, class: "near" });
    el("stop", fade, { offset: 1, class: "far" });
    const hatch = el("pattern", defs, { id: "frontHatch", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
    el("path", hatch, { d: "M0 0V7" });
    const clip = el("rect", el("clipPath", defs, { id: "frontClip" }));
    const grid = el("g", svg, { class: "axes" });
    const zone = el("rect", svg, { class: "zone", fill: "url(#frontHatch)" });
    const held = el("g", svg, { "clip-path": "url(#frontClip)" });
    const area = el("path", held, { class: "area", fill: "url(#frontFade)" });
    const glow = el("path", held, { class: "glow" });
    const edge = el("path", held, { class: "edge" });
    const cross = el("g", svg, { class: "cross" });
    const crossLine = el("path", cross), crossX = el("text", cross, { "text-anchor": "middle" }), crossY = el("text", cross, { "text-anchor": "end" });
    const dots = el("g", svg);
    const aim = el("g", svg, { class: "aim" });
    el("path", aim, { d: "M-15 -8V-15H-8M8 -15H15V-8M15 8V15H8M-8 15H-15V8" });
    const line = el("g", svg, { class: "limit", tabindex: 0, role: "slider", "aria-label": "每 Token 上限，毫秒" });
    const rod = el("path", line, { class: "rod" });
    const grip = el("rect", line, { class: "grip", width: 24, x: -12 });
    const flag = el("rect", line, { class: "flag", height: 22, y: 6, rx: 5 });
    const flagText = el("text", line, { y: 21, "text-anchor": "middle" });
    const nameX = el("text", svg, { class: "name", "text-anchor": "middle" }), nameY = el("text", svg, { class: "name", x: 6, y: 21 });
    nameX.textContent = "每个用户的速度（token/秒）";

    const nodes = new Map();
    const view = spring({ mx: 1, my: 1 }), limit = spring({ at: 0, on: 0 }), mark = spring({ x: 0, y: 0, on: 0, size: 1 });
    let W = 0, H = 0, ms = null, best = null, over = null, dragging = false, frame = 0, last = 0, fresh = true, ticks = "";

    const X = (v) => PAD.left + (v / view.now.mx) * (W - PAD.left - PAD.right);
    const Y = (v) => H - PAD.bottom - (v / view.now.my) * (H - PAD.top - PAD.bottom);
    const speedOf = (value) => (value ? Math.min(1000 / value, view.goal.mx) : 0);

    function axes() {
      const { mx, my } = view.goal, key = [mx, my, W, H].join();
      if (key === ticks) return;
      ticks = key;
      grid.replaceChildren();
      const add = (axis, max, parts) => {
        for (let v = 0, s = step(max, parts); v <= max; v += s) {
          const tick = el("g", grid, { "data-axis": axis, "data-v": v });
          if (axis === "y") el("path", tick);
          el("text", tick, { "text-anchor": axis === "y" ? "end" : "middle" }).textContent = +v.toFixed(3);
        }
      };
      add("y", my, H < 240 ? 3 : 5);
      add("x", mx, W < 420 ? 4 : 7);
    }

    // Names stand where they cover neither a point nor another name.
    function names() {
      const shown = [...nodes.values()].filter((n) => n.named).sort((a, b) => b.rank - a.rank);
      const gx = (v) => PAD.left + (v / view.goal.mx) * (W - PAD.left - PAD.right);
      const gy = (v) => H - PAD.bottom - (v / view.goal.my) * (H - PAD.top - PAD.bottom);
      const taken = [...nodes.values()].map((n) => [gx(n.at.goal.x) - 9, gy(n.at.goal.y) - 9, 18, 18]);
      const top = nodes.get(best);
      if (top) taken.push([gx(top.at.goal.x) - 15, gy(top.at.goal.y) - 15, 30, 30]);
      for (const n of shown) {
        n.width = 0;
        const px = gx(n.at.goal.x), py = gy(n.at.goal.y), w = n.width || (n.width = n.name.getComputedTextLength() + 4);
        const far = n === top ? 6 : 0;
        const places = [[14 + far, 4], [-w - 14 - far, 4], [-w / 2, -16 - far], [-w / 2, 25 + far], [10, -13], [10, 21], [-w - 10, -13], [-w - 10, 21]];
        const cost = ([dx, dy]) => {
          const a = [px + dx, py + dy - 11, w, 14];
          let sum = a[0] < PAD.left || a[0] + w > W - 4 || a[1] < 30 || a[1] + 14 > H - PAD.bottom ? 9 : 0;
          for (const b of taken) if (a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]) sum++;
          return sum;
        };
        const place = places.reduce((x, y) => (cost(y) < cost(x) ? y : x));
        taken.push([px + place[0], py + place[1] - 11, w, 14]);
        n.at.to({ ox: place[0], oy: place[1] });
        if (!n.at.now.tag) Object.assign(n.at.now, { ox: place[0], oy: place[1] });
      }
    }

    function paint() {
      const base = Y(0), lx = X(limit.now.at), right = W - PAD.right;
      for (const tick of grid.children) {
        const v = +tick.dataset.v, text = tick.lastChild;
        if (tick.dataset.axis === "y") {
          put(tick.firstChild, { d: `M${PAD.left} ${Y(v)}H${right}` });
          put(text, { x: PAD.left - 10, y: Y(v) + 4 });
        } else put(text, { x: X(v), y: base + 19 });
      }
      // Every configuration holds up the surface to its left; one that fails sinks out of it.
      const steps = [...nodes.values()].map((n) => [n.at.now.x, n.at.now.y * n.at.now.hold]).filter((s) => s[1] > 0.001 * view.now.my).sort((a, b) => b[0] - a[0]);
      let path = "", high = 0;
      for (const [x, y] of steps) {
        if (y <= high) continue;
        path += (path ? "H" : "M") + X(x) + (path ? "" : " " + base) + "V" + Y(y);
        high = y;
      }
      if (path) path += "H" + PAD.left;
      put(edge, { d: path });
      put(glow, { d: path });
      put(area, { d: path ? path + "V" + base + "Z" : "" });
      put(clip, { x: Math.max(lx, PAD.left), y: 0, width: Math.max(0, W - lx), height: Math.max(0, base) });
      put(zone, { x: PAD.left, y: PAD.top - 6, width: Math.max(0, lx - PAD.left), height: Math.max(0, base - PAD.top + 6), opacity: limit.now.on });
      put(rod, { d: `M0 ${PAD.top - 12}V${Math.max(PAD.top - 12, base)}` });
      put(grip, { height: Math.max(0, base) });
      put(line, { transform: `translate(${lx})` });
      for (const n of nodes.values()) {
        const s = n.at.now, big = Math.max(s.front, s.near), r = 5 + 3 * big, cx = X(s.x), cy = Y(s.y);
        put(n.g, { transform: `translate(${cx} ${cy})`, opacity: s.show * (0.42 + 0.58 * Math.max(s.good, s.near)) });
        put(n.track, { r, opacity: big });
        put(n.arc, { r, "stroke-dasharray": `${100 * Math.min(1, Math.max(0, s.share))} 100`, "stroke-opacity": s.share > 0.004 ? big : 0 });
        put(n.core, { r: 2.6 + 0.7 * big });
        put(n.notch, { d: `M0 ${-r - 2.4}V${-r + 2.4}`, transform: `rotate(${360 * s.need})`, opacity: s.near });
        put(n.name, { x: s.ox, y: s.oy, opacity: s.tag });
        put(n.fall, { d: `M0 ${-r - 2}V${Y(s.full) - cy}M-4 ${Y(s.full) - cy}H4`, opacity: Y(s.full) < cy - r - 5 ? 0.7 * s.near : 0 });
        put(n.bars, { d: `M0 ${Y(n.ymax) - cy}V${Y(n.ymin) - cy}M${X(n.xmin) - cx} 0H${X(n.xmax) - cx}`, opacity: 0.8 * s.near });
      }
      const m = mark.now;
      put(aim, { transform: `translate(${X(m.x)} ${Y(m.y)}) scale(${m.size})`, opacity: m.on });
      const n = nodes.get(over);
      cross.classList.toggle("on", Boolean(n));
      if (n) {
        const cx = X(n.at.now.x), cy = Y(n.at.now.y);
        put(crossLine, { d: `M${PAD.left} ${cy}H${cx - 12}M${cx} ${cy + 12}V${base}` });
        put(crossX, { x: cx, y: base + 19 });
        put(crossY, { x: PAD.left - 10, y: cy + 4 });
        crossX.textContent = tidy(n.at.goal.x);
        crossY.textContent = tidy(n.at.goal.y);
      }
    }

    function tick(time) {
      const dt = Math.min(0.033, (time - last) / 1000 || 0.016);
      last = time;
      const scale = { x: view.goal.mx, y: view.goal.my, full: view.goal.my, mx: view.goal.mx, my: view.goal.my, at: view.goal.mx, ox: 90, oy: 90 };
      let busy = false;
      for (const s of [view, limit, mark, ...[...nodes.values()].map((n) => n.at)]) busy = s.move(dt, scale) || busy;
      for (const [key, n] of nodes)
        if (n.gone && n.at.now.show < 0.01) {
          n.g.remove();
          nodes.delete(key);
        }
      paint();
      frame = busy ? requestAnimationFrame(tick) : 0;
    }
    function run() {
      if (calm.matches) {
        for (const s of [view, limit, mark, ...[...nodes.values()].map((n) => n.at)]) s.jump();
        return paint();
      }
      if (frame) return;
      last = performance.now();
      frame = requestAnimationFrame(tick);
    }

    function flagged() {
      const text = ms ? "≤ " + +ms.toFixed(1) + " ms" : "不限";
      flagText.textContent = text;
      const w = text.length * 7 + 16;
      put(flag, { width: w });
      // At the right end the flag stays inside, at the left end off the axis title.
      const x = X(limit.goal.at), left = nameY.getComputedTextLength() + 14;
      const shift = Math.min(0, W - 4 - x - w / 2) + Math.max(0, left - x + w / 2);
      put(flag, { x: shift - w / 2 });
      put(flagText, { x: shift });
      put(line, { "aria-valuemin": 1, "aria-valuemax": 2000, "aria-valuenow": ms || 2000, "aria-valuetext": text });
      line.classList.toggle("off", !ms);
    }

    const caption = (n, key) => n.label + (key === over ? " · 达标 " + Math.round(100 * n.at.goal.share) + "%" : "");
    // After the language had its turn, so that widths are those of the words shown.
    const fit = () =>
      queueMicrotask(() => {
        flagged();
        names();
        run();
      });
    function hover(key) {
      if (key === over) return;
      over = nodes.has(key) ? key : null;
      for (const [k, n] of nodes) {
        n.g.classList.toggle("lit", k === over);
        n.name.textContent = caption(n, k);
        n.named = n.front || k === best || k === over;
        n.at.to({ near: Number(k === over), tag: Number(n.named) });
      }
      fit();
    }

    const put1 = (value, live) => {
      ms = value;
      limit.jump({ at: speedOf(ms), on: 1 });
      flagged();
      on.limit(ms, live);
      run();
    };
    const from = (event) => {
      const speed = ((event.clientX - svg.getBoundingClientRect().left - PAD.left) / (W - PAD.left - PAD.right)) * view.goal.mx;
      if (speed < 0.02 * view.goal.mx) return null;
      const value = 1000 / Math.min(speed, view.goal.mx);
      return value >= 20 ? Math.round(value) : Math.round(value * 2) / 2;
    };
    line.onpointerdown = (event) => {
      if (event.button) return;
      dragging = true;
      line.setPointerCapture(event.pointerId);
      line.classList.add("held");
      hover(null);
    };
    line.onpointermove = (event) => {
      if (!dragging) return;
      const value = from(event);
      if (value !== ms) put1(value, true);
    };
    line.onpointerup = line.onpointercancel = () => {
      if (!dragging) return;
      dragging = false;
      line.classList.remove("held");
      on.limit(ms, false);
    };
    line.onkeydown = (event) => {
      // Right means faster, so a lower limit, as on the axis.
      const by = { ArrowRight: -1, ArrowUp: -1, ArrowLeft: 1, ArrowDown: 1 }[event.key];
      if (!by) return;
      event.preventDefault();
      put1(Math.max(1, (ms || Math.round(1000 / (0.05 * view.goal.mx))) + by * (event.shiftKey ? 10 : 1)), false);
    };

    return {
      hover,
      focus: (yes) => line.classList.toggle("asked", yes),
      resize() {
        W = box.clientWidth;
        H = box.clientHeight;
        if (W < 200 || H < 100) return;
        if (!svg.isConnected) box.replaceChildren(svg);
        put(svg, { width: W, height: H });
        put(nameX, { x: PAD.left + (W - PAD.left - PAD.right) / 2, y: H - 5 });
        axes();
        fit();
      },
      // rows: key, x, y with their spread, full (throughput without limits), share, meets, front, single, label.
      set(rows, { limit: value, need, unit, chosen }) {
        W = box.clientWidth;
        H = box.clientHeight;
        nameY.textContent = unit;
        view.to({ mx: 1.08 * Math.max(...rows.map((r) => r.xmax)), my: 1.08 * Math.max(...rows.map((r) => Math.max(r.full, r.ymax))) });
        if (fresh) view.jump();
        const before = ms;
        if (!dragging) {
          ms = value;
          limit.to({ at: speedOf(ms), on: 1 });
          if (fresh) limit.jump();
        }
        best = chosen;
        const keys = new Set(rows.map((r) => r.key));
        for (const [key, n] of nodes)
          if (!keys.has(key)) {
            n.gone = true;
            n.named = false;
            n.at.to({ show: 0, hold: 0, tag: 0 });
          }
        for (const row of rows) {
          let n = nodes.get(row.key);
          if (!n) {
            const g = el("g", dots, { class: "dot" });
            n = { g, at: spring({ x: row.x, y: 0, full: row.full, share: 0, good: 0, hold: 0, front: 0, near: 0, tag: 0, need, show: 0, ox: 14, oy: 4 }) };
            for (const part of ["fall", "bars"]) n[part] = el("path", g, { class: part });
            for (const part of ["track", "arc", "core"]) n[part] = el("circle", g, { class: part, pathLength: 100 });
            put(n.arc, { transform: "rotate(-90)" });
            n.notch = el("path", g, { class: "notch" });
            n.name = el("text", g);
            el("circle", g, { class: "touch", r: 14 });
            g.onpointerenter = () => !dragging && on.hover(row.key);
            g.onpointerleave = () => on.hover(null);
            g.onclick = () => on.pick(row.key);
            nodes.set(row.key, n);
          }
          n.gone = false;
          n.label = row.label;
          Object.assign(n, { front: row.front, xmin: row.xmin, xmax: row.xmax, ymin: row.ymin, ymax: row.ymax, named: row.front || row.key === best || row.key === over });
          n.rank = (row.key === best ? 2 : 0) + (row.front ? 1 : 0);
          n.g.setAttribute("class", ["dot", row.meets && "good", row.single && "single", row.key === best && "best", row.key === over && "lit"].filter(Boolean).join(" "));
          // The change runs outwards from the line that caused it.
          const away = Math.abs(row.x - limit.goal.at) / view.goal.mx, delay = dragging ? 0 : fresh ? 0.35 * (row.x / view.goal.mx) : before !== ms ? 0.16 * away : 0;
          n.at.to(
            { x: row.x, y: row.y, full: row.full, share: row.share, good: Number(row.meets), hold: Number(row.meets && row.front), front: Number(row.front || row.key === best), near: Number(row.key === over), tag: Number(n.named), need, show: 1 },
            delay,
          );
          n.name.textContent = caption(n, row.key);
        }
        const top = rows.find((r) => r.key === best);
        if (top) {
          mark.to({ x: top.x, y: top.y, on: 1, size: 1 });
          if (!mark.now.on) Object.assign(mark.now, { x: top.x, y: top.y, size: 1.9 });
        } else mark.to({ on: 0, size: 1.5 });
        if (W < 200 || H < 100) return;
        if (!svg.isConnected) box.replaceChildren(svg);
        put(svg, { width: W, height: H });
        put(nameX, { x: PAD.left + (W - PAD.left - PAD.right) / 2, y: H - 5 });
        axes();
        fresh = false;
        fit();
      },
      clear() {
        nodes.clear();
        dots.replaceChildren();
        mark.jump({ on: 0 });
        over = best = null;
        fresh = true;
      },
    };
  };
})();
