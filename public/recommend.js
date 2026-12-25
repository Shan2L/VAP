// Best measured configuration of one collection. Every number comes from a finished run.
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (x) =>
    String(x).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const n = (x, digits = 0) => (Number.isFinite(x) ? x.toFixed(digits) : "—");
  let data = null,
    // The id of the open collection.
    chosen = null,
    perCard = true,
    view = "map",
    asked = 0,
    timer = null,
    clock = null;

  const cards = (p) => {
    const ids = p.devices.map((d) => Number(d.split("renderD")[1])).sort((a, b) => a - b);
    const run = ids.length > 2 && ids[ids.length - 1] - ids[0] === ids.length - 1;
    return run ? ids[0] + "–" + ids[ids.length - 1] : ids.join("、");
  };
  const short = (x) => (x || "").split("/").pop();
  const WORDS = { image_tag: "镜像", image_name: "镜像名", runner: "引擎", model: "模型", host: "机器" };
  const value = (key, x) => {
    if (x === undefined || x === null) return "没设";
    if (key !== "image_tag") return String(x);
    const text = String(x), version = text.match(/vllm[-_]?(\d[\w.]*)/i);
    return version ? "vLLM " + version[1] : text;
  };
  const differs = (row) =>
    Object.entries(row.differs || {}).map(([k, v]) => (WORDS[k] || k.replace(/^env\./, "")) + " " + value(k, v));
  const extra = (p) => {
    const all = differs(p);
    return all.slice(0, 2).join("，") + (all.length > 2 ? " 等 " + all.length + " 项" : "");
  };
  const name = (p) => p.parallel + " · 并发 " + p.concurrency + (extra(p) ? " · " + extra(p) : "");
  const full = (p) => name(p) + "（卡 " + cards(p) + "）";
  const range = (v, digits) =>
    n(v.mean, digits) + (n(v.max, digits) !== n(v.min, digits) ? "<small>" + n(v.min, digits) + "–" + n(v.max, digits) + "</small>" : "");
  // Only answers within the limits count; old runs without single requests count whole.
  const speed = (p) => p.goodput?.tok_s || p.output_tok_s;
  const rate = (p, key) => speed(p)[key] / (data.per_card ? p.gpus : 1);
  const percent = (x) => n(100 * x) + "%";
  const percentile = () => "P" + $("share").value;
  const LIMITS = ["ttft_s", "tpot_ms", "share", "gpus"];
  const STORE = "vap.goal.v1";
  function say(text, bad = false) {
    $("message").textContent = text;
    $("message").classList.toggle("bad", bad);
  }
  async function ask(body, path = "/api/recommend") {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const reply = await res.json().catch(() => null);
    if (res.status === 401) return location.assign("/");
    if (!res.ok || !reply) throw Error(reply?.message || "请求失败 · HTTP " + res.status);
    return reply;
  }

  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let said = null;
  function verdict(group) {
    const c = group.choice,
      points = group.points,
      best = points[c.best];
    let title, text;
    if (c.status === "none") {
      const near = [...points].filter((p) => p.goodput).sort((a, b) => b.goodput.share.min - a.goodput.share.min || rate(b, "mean") - rate(a, "mean"))[0];
      title = "没有满足目标的配置";
      text = "已测的 " + points.length + " 个配置都没做到。" +
        (near?.goodput.share.min > 0 ? "最接近的是 " + full(near) + "，有 " + percent(near.goodput.share.min) + " 的请求达标。" : "") + "可以放宽目标，或者再测别的配置。";
    } else if (points.length < 2) {
      title = "只有一个配置，还不能比较";
      text = "目前只测过 " + full(best) + "。至少再测一个配置才有推荐。";
    } else if (c.status === "best") {
      title = "推荐 " + name(best);
      text = "用卡 " + cards(best) + "，测了 " + best.runs.length + " 次，最差的一次也高于其他满足目标的配置。";
    } else if (c.status === "tie") {
      title = "分不出高低";
      text = full(best) + " 平均最高，但和 " + c.ties.map((i) => full(points[i])).join("、") + " 的重复测试范围重叠。";
    } else {
      title = "暂时领先：" + name(best);
      text = "用卡 " + cards(best) + "。有配置只测过一次，波动未知，还不能定论。";
    }
    if (said !== title) {
      said = title;
      if (!still.matches) $("verdict").animate([{ opacity: 0.25 }, { opacity: 1 }], { duration: 260, easing: "ease-out" });
    }
    const next = c.next.map((i) => "<li>" + esc(full(points[i])) + "，再测一次</li>").join("");
    const faults = best?.faults?.length
      ? '<details class="planWarn"><summary>' + esc([...new Set(best.faults.map((t) => t.split(" ")[0]))].join("、")) +
        " 有异常，修好后结果可能不同</summary>" + esc(best.faults.join("；")) + "</details>"
      : "";
    const out = data.skipped.length
      ? "<details><summary>" + data.skipped.length + " 次没有参加比较</summary><ul>" +
        data.skipped.map((x) => "<li>" + esc(x.run) + "：" + esc(x.reason) + "</li>").join("") + "</ul></details>"
      : "";
    // The map gives narrow strips to a close neighbour, the pick does not.
    const near = now === "map" && best && map.region().map((i) => points[i]).filter((p) => p.meets).sort((a, b) => rate(b, "mean") - rate(a, "mean"))[0], gap = near && near !== best && !map.region().includes(c.best) ? 1 - rate(near, "mean") / rate(best, "mean") : 0;
    const joined = gap > 0 && gap < 0.06 ? "<p>" + esc(name(near) + " 只低 " + n(100 * gap, 1) + "%。这里领先的范围太窄，地图上并给了它。") + "</p>" : "";
    const sums = best?.goodput
      ? '<dl class="sums">' + [
          [data.per_card ? "每卡达标吞吐" : "总达标吞吐", n(rate(best, "mean")), "tok/s"],
          ["达标请求", n(100 * best.goodput.share.mean), "%"],
          ["首 Token " + percentile(), n(best.ttft_ms.mean / 1000, 1), "秒"],
          ["每 Token " + percentile(), n(best.tpot_ms.mean, 1), "毫秒"],
        ].map(([k, v, u]) => "<div><dt>" + k + "</dt><dd>" + v + "<small>" + u + "</small></dd></div>").join("") + "</dl>"
      : "";
    const list = '<p><a href="/public/batch.html?id=' + data.collection.id + '&add=1">追加实验</a></p>';
    $("verdict").innerHTML =
      '<h2 class="' + (c.status === "best" && points.length > 1 ? "" : "open") + '">' + esc(title) + "</h2>" + sums + "<p>" + esc(text) + "</p>" + joined + faults +
      (next ? "<h3>接下来测什么</h3><ul>" + next + "</ul>" + list : "") + out;
  }

  // --- the chart -------------------------------------------------------------

  const idOf = (p) => JSON.stringify([p.parallel, p.devices, p.concurrency, p.differs]);
  const group = () => data?.groups[Number($("group").value) || 0];
  function drag(limits, live) {
    for (const [id, x] of Object.entries(limits)) $(id).value = x ?? "";
    clearTimeout(timer);
    if (!live) return load();
    follow();
    // The table waits until the pointer rests.
    timer = setTimeout(load, 220);
  }
  const map = window.vapMap($("map"), {
    limits: (ttft_s, tpot_ms, live) => drag({ ttft_s, tpot_ms }, live),
    hover: (at) => light(at),
  });
  const chart = window.vapFrontier($("frontier"), {
    limit: (tpot_ms, live) => drag({ tpot_ms }, live),
    hover: (key) => light(group()?.points.findIndex((p) => idOf(p) === key) ?? -1),
    pick(key) {
      const p = group()?.points.find((x) => idOf(x) === key);
      if (p && open !== p.runs[0]) explain(p.runs[0]);
    },
  });
  // The same configuration in the chart and in the table.
  function light(at) {
    const p = group()?.points[at];
    chart.hover(p ? idOf(p) : null);
    map.hover(at);
    for (const row of $("points").querySelectorAll("[data-at]")) row.classList.toggle("lit", Number(row.dataset.at) === at);
  }
  const HINTS = {
    map: ["点或拖动白点换要求，颜色越亮每卡吞吐越高", "每一块是在这两项延迟上限下，达标吞吐最高的配置。太窄的条并给相差 5% 以内的大块。没有插值，全部来自实测。实验一开始就把请求压满，第一批的首 Token 会偏慢。"],
    front: ["右上更好，圆环是达标率，空心只测过一次", "前沿按首 Token、每 Token 和达标吞吐三项一起比，所以有的前沿配置在图上看着不占优。达标吞吐只算两项延迟都没超的请求。"],
  };
  // Old runs without single requests can only be shown as points.
  let now = view;
  function plot(group) {
    if (data.mapped && !group.map) map.clear();
    // Drawn even while hidden, so that it is there when asked for.
    map.set(group.map, {
      ttft_s: Number($("ttft_s").value) || null,
      tpot_ms: Number($("tpot_ms").value) || null,
      per_card: data.per_card,
      names: label(group.points),
      percentile: percentile(),
    });
    now = map.ready() ? view : "front";
    for (const b of $("view").children) b.setAttribute("aria-pressed", String(b.dataset.view === now));
    $("view").firstChild.disabled = !map.ready();
    $("map").hidden = now !== "map";
    $("frontier").hidden = now === "map";
    $("hint").textContent = now === "map" && !data.per_card ? "点或拖动白点换要求，颜色越亮总吞吐越高" : HINTS[now][0];
    $("hint").title = HINTS[now][1];
    if (now === "map") return;
    const per = (p) => (data.per_card ? p.gpus : 1);
    const best = group.points[group.choice.best];
    chart.set(
      group.points.map((p) => ({
        key: idOf(p),
        x: 1000 / p.tpot_ms.mean,
        xmin: 1000 / p.tpot_ms.max,
        xmax: 1000 / p.tpot_ms.min,
        y: rate(p, "mean"),
        ymin: rate(p, "min"),
        ymax: rate(p, "max"),
        full: p.output_tok_s.mean / per(p),
        share: p.goodput ? p.goodput.share.mean : Number(p.meets),
        meets: p.meets,
        front: p.frontier,
        single: p.runs.length < 2,
        label: p.parallel + " c" + p.concurrency,
      })),
      {
        limit: Number($("tpot_ms").value) || null,
        need: Number($("share").value) / 100 || 0,
        unit: (data.per_card ? "每卡达标吞吐" : "总达标吞吐") + "（token/秒）",
        chosen: best ? idOf(best) : null,
      },
    );
  }

  // Only as long as it takes to tell the configurations apart.
  function label(points) {
    const kinds = (p) => new Set(points.filter((x) => x.parallel === p.parallel).map((x) => differs(x).join())).size;
    return points.map((p) => p.parallel + (extra(p) && kinds(p) > 1 ? " · " + differs(p)[0] : ""));
  }

  function table(group) {
    const rows = group.points
      .map((p, i) => ({ p, i }))
      .sort((a, b) => rate(b.p, "mean") - rate(a.p, "mean"));
    $("points").innerHTML =
      "<thead><tr><th>配置</th><th>卡</th><th data-en=\"Runs\">次数</th><th>" + (data.per_card ? "每卡达标吞吐" : "总达标吞吐") +
      '</th><th>达标率</th><th title="和用同样多的卡多开几份小配置相比，大于 1 就是超线性">比多开几份</th><th>总吞吐</th>' + "<th>首 Token " + percentile() + " 秒</th><th>每 Token " + percentile() + " ms</th><th>说明</th></tr></thead><tbody>" +
      rows
        .map(({ p, i }) => {
          const badges = [];
          const notes = [];
          const needsShare = Number($("share").value) && (Number($("ttft_s").value) || Number($("tpot_ms").value));
          if (p.frontier) badges.push('<span class="pill front">前沿</span>');
          if (p.faults?.length) badges.push('<span class="pill warn">有异常的卡</span>');
          if (!p.goodput && needsShare) notes.push("缺少逐条请求记录，无法核验达标率");
          else if (!p.meets) notes.push("没达到目标");
          if (p.goodput?.late.mean > 0.005) notes.push(percent(p.goodput.late.mean) + " 的请求首 Token 太慢");
          if (p.goodput?.slow.mean > 0.005) notes.push(percent(p.goodput.slow.mean) + " 的请求每 Token 太慢");
          if (!p.goodput) notes.push("没有逐条请求的记录，按全部吞吐算");
          if (p.kv_full) notes.push("KV 缓存一直占满，请求在排队");
          if (p.dropped.length) notes.push(p.dropped.length + " 次因 KV 缓存占满未计入");
          if (!p.faults) notes.push("机器没测过");
          const out = { mean: rate(p, "mean"), min: rate(p, "min"), max: rate(p, "max") };
          const met = p.goodput && Object.fromEntries(Object.entries(p.goodput.share).map(([k, v]) => [k, 100 * v]));
          const v = p.versus,
            versus = !v ? "—" : v.ratio ? n(v.ratio, 2) + "<small>对 " + esc(v.parallel + " c" + v.concurrency) + "</small>"
              : "<small>更少的卡都不达标</small>";
          const first = Object.fromEntries(Object.entries(p.ttft_ms).map(([k, v]) => [k, v / 1000]));
          const over = (v, id) => (Number($(id).value) && v.mean > Number($(id).value) ? '<td class="over">' : "<td>");
          if (!p.goodput) notes.push("延迟是平均值");
          const noteHtml = badges.join("") + (notes.length ? "<span>" + esc(notes.join("，")) + "</span>" : "");
          return (
            "<tr tabindex=\"0\" data-at=\"" + i + "\" data-run=\"" + esc(p.runs[0]) + "\"" + (i === group.choice.best ? ' class="best"' : "") + ' title="' + esc(p.runs.join("\n")) + '"><th>' + esc(p.parallel + " · 并发 " + p.concurrency) + (extra(p) ? '<small title="' + esc(differs(p).join("\n")) + '">' + esc(extra(p)) + "</small>" : "") +
            "</th><td>" + esc(cards(p)) + "</td><td>" + p.runs.length + "</td><td>" + range(out, 1) + "</td><td>" + (met ? range(met, 0).replace(/^\d+/, "$&%") : "—") + "</td><td>" + versus + "</td><td>" + range(p.output_tok_s, 0) + "</td>" +
            over(first, "ttft_s") + range(first, 1) + "</td>" + over(p.tpot_ms, "tpot_ms") + range(p.tpot_ms, 1) + "</td><td class=\"notesCell\">" + noteHtml + "</td></tr>"
          );
        })
        .join("") + "</tbody>";
  }

  // --- why one layout is as fast as it is --------------------------------------

  // Answers by run name; the open row survives a refresh of the table.
  const why = new Map();
  let open = null;
  function ledger(w) {
    if (!w) return '<p class="dim">正在分析 Trace，第一次可能要等一会儿…</p>';
    if (w.reason) {
      const add = data?.collection?.id ? ' <a href="/public/batch.html?id=' + encodeURIComponent(data.collection.id) + '">追加实验</a>' : "";
      return '<p class="dim">' + esc(w.reason) + add + "</p>";
    }
    const top = Math.max(...w.rows.map((r) => r.ms));
    const bar = (ms, kind) => '<i class="' + kind + '" style="width:' + (100 * Math.max(0, ms)) / top + '%"></i>';
    const rows = w.rows
      .map((r) => {
        const [least, own] = r.limits || [];
        const bars = r.limits ? bar(least, "base") + bar(own - least, "cost") + bar(r.ms - own, "odd") : bar(r.ms, "open");
        const limits = r.limits ? "<td>" + n(least, 1) + "</td><td>" + n(own, 1) + "</td>" : '<td colspan="2" class="dim">未知</td>';
        return '<tr><th title="' + esc(r.note) + '">' + esc(r.name) + "</th>" + limits + "<td><b>" + n(r.ms, 1) + "</b></td><td><div>" + bars + "</div></td></tr>";
      })
      .join("");
    const save = [...w.rows].filter((r) => r.limits).sort((a, b) => b.ms - b.limits[1] - (a.ms - a.limits[1]))[0];
    const facts = ["换并行方式最多能省 " + n(w.layout_ms, 1) + " ms，优化软件最多能省 " + n(w.software_ms, 1) + " ms。还有 " + n(w.open_ms, 1) + " ms 没有可靠的上限。"];
    if (save) facts.push("离上限最远的是" + save.name + "：上限 " + n(save.limits[1], 1) + "，实测 " + n(save.ms, 1) + " ms。");
    if (w.kv) facts.push("KV 缓存不够：" + n(100 * w.kv.kv_blocked, 0) + "% 的时间有请求在排队，抢占 " + n(w.kv.preemptions, 0) + " 次，平均 " + n(w.kv.running, 0) + " 个请求在跑，设定是 " + w.kv.asked + "。先加显存或降并发，再看其他损失。");
    if (w.unlike) facts.push("同样在生成开头，Trace 里每 Token " + n(w.unlike[0], 1) + " ms，压测是 " + n(w.unlike[1], 1) + " ms。抓到的几步不能代表压测，各项只能参考。");
    if (w.shapeless_ms >= 0.5) facts.push("矩阵乘里有 " + n(w.shapeless_ms, 1) + " ms 读不出矩阵大小，它的上限偏低。");
    const list = (label, items) => (items.length ? "<h4>" + label + "</h4><ul>" + items.map((x) => "<li>" + esc(x) + "</li>").join("") + "</ul>" : "");
    const targetRun = w.trace_run || open;
    const links = targetRun
      ? '<p class="whyLinks"><a href="/public/workspace.html?run=' + encodeURIComponent(targetRun) + '">打开 Trace 分析</a>' +
        (w.shapes?.run && w.shapes.run !== targetRun
          ? ' · <a href="/public/workspace.html?base=' + encodeURIComponent(w.shapes.run) + "&run=" + encodeURIComponent(targetRun) + '">' + esc("与 " + w.shapes.parallel + " 对比 Trace") + "</a>"
          : "") +
        "</p>"
      : "";
    const mustMs = w.rows.reduce((s, r) => s + (r.limits ? r.limits[0] : 0), 0);
    const unknownMs = Math.max(0, w.measured_ms - mustMs - w.layout_ms - w.software_ms);
    const totalMs = Math.max(0.001, mustMs + w.layout_ms + w.software_ms + unknownMs);
    const seg = (ms, cls, label) =>
      ms > 0.02 ? '<i class="' + cls + '" style="flex:' + ms / totalMs + '" title="' + esc(label + " " + n(ms, 1) + " ms") + '"></i>' : "";
    const waterfall =
      '<div class="whyTotal" aria-label="总耗时构成">' +
      seg(mustMs, "base", "必须花的") +
      seg(w.layout_ms, "cost", "换并行能省") +
      seg(w.software_ms, "odd", "优化能省") +
      seg(unknownMs, "open", "上限未知") +
      "</div>";
    return (
      '<div class="why"><table><thead><tr><th>每 Token 毫秒</th><td>整机上限</td><td>这种并行的上限</td><td>实测</td><td><span class="key">' +
      '<i class="base"></i>必须花的<i class="cost"></i>换并行能省<i class="odd"></i>优化能省<i class="open"></i>上限未知</span></td></tr></thead><tbody>' + rows +
      "</tbody></table><div><h3>" + esc("实测每 Token " + n(w.measured_ms, 1) + " ms") + "</h3>" + waterfall + facts.map((x) => "<p>" + esc(x) + "</p>").join("") +
      list("实际用的通信方式", w.exchange ? [w.exchange] : []) + list("这次实验的问题", w.problems) + links +
      '<p class="dim">' + esc("上限用本机正常的卡和链路实测值算：显存 " + n(w.speed.memory_gb_s, 0) + " GB/s，算力 " + n(w.speed.tflops, 0) + " TFLOPS，链路 " + n(w.speed.link_gb_s, 0) + " GB/s。矩阵大小取自 " + w.shapes.parallel + " 的 Trace。") + "</p></div></div>"
    );
  }
  function unfold() {
    $("points").querySelector(".whyRow")?.remove();
    const row = open && [...$("points").querySelectorAll("tr[data-run]")].find((tr) => tr.dataset.run === open);
    for (const tr of $("points").querySelectorAll("tr[data-run]")) tr.setAttribute("aria-expanded", String(tr === row));
    if (row) row.insertAdjacentHTML("afterend", '<tr class="whyRow"><td colspan="10">' + ledger(why.get(open)) + "</td></tr>");
  }
  const toTop = () => $("points").querySelector('[aria-expanded="true"]')?.scrollIntoView({ block: "start", behavior: "smooth" });
  async function explain(run) {
    open = open === run ? null : run;
    unfold();
    if (!open) return;
    if (why.has(run)) return toTop();
    try {
      const reply = await ask({ collection: chosen, run }, "/api/explain");
      if (reply) why.set(run, reply);
    } catch (e) {
      why.set(run, { reason: e.message });
      if (open === run) unfold();
      why.delete(run);
      return;
    }
    if (open !== run) return;
    unfold();
    toTop();
  }

  const spots = () => new Map([...$("points").querySelectorAll("tr[data-run]")].map((tr) => [tr.dataset.run, tr.getBoundingClientRect().top]));
  function glide(places) {
    if (still.matches) return;
    for (const tr of $("points").querySelectorAll("tr[data-run]")) {
      const by = places.get(tr.dataset.run) - tr.getBoundingClientRect().top;
      if (by) tr.animate([{ transform: `translateY(${by}px)` }, { transform: "none" }], { duration: 420, easing: "cubic-bezier(0.22, 1, 0.36, 1)" });
    }
  }
  function show(moving = false) {
    const group = data.groups[Number($("group").value) || 0],
      places = spots();
    $("answer").hidden = !group;
    if (!group) return;
    plot(group);
    verdict(group);
    if (moving) return;
    table(group);
    unfold();
    glide(places);
  }

  // --- choosing a collection -------------------------------------------------

  const when = (text) => text.slice(5, 16);
  function card(c) {
    const left = c.runs - c.done - c.failed;
    const note = [c.done + " / " + c.runs + " 次完成", c.failed && c.failed + " 次失败", left && c.state === "running" && "还在跑"];
    const state = c.layouts.length ? note.filter(Boolean).join("，") : c.done ? "没有可比较的结果" : c.runs ? "还没有跑完的实验" : "还没有实验，点开来加";
    return `<button class="card" data-id="${c.id}" ${c.layouts.length ? "" : "data-empty"}><b>${esc(c.name)}</b><time>${esc(when(c.created))}</time><span>${esc(short(c.model) + " · " + c.host)}</span><div>${c.layouts
      .map((x) => `<em>${esc(x)}</em>`)
      .join("")}<small>${esc(state)}</small></div></button>`;
  }
  async function pick() {
    const turn = ++asked;
    clearTimeout(clock);
    data = null;
    $("title").textContent = "并行配置推荐";
    document.title = "VAP · 并行配置推荐";
    $("about").textContent = "";
    for (const id of ["back", "scope", "subview", "edit", "goal", "answer"]) $(id).hidden = true;
    $("make").hidden = false;
    say("正在读取…");
    let found;
    try {
      found = await ask({ list: true });
    } catch (e) {
      if (turn === asked) say(e.message, true);
      return;
    }
    if (turn !== asked || !found) return;
    say(found.items.length ? "先选一个 Collection，推荐只在它测过的配置里比较。" : "");
    const items = found.items.map(card).join("");
    $("picker").innerHTML =
      items ? '<div class="cards">' + items + "</div>" : '<div class="none"><h2>还没有可以比较的 Collection</h2><p>先建一个 Collection，在里面选并行计划跑一批实验，之后也可以继续追加。推荐只在同一个 Collection 里比较。</p><a class="btn" href="/public/batch.html?new=1">新建 Collection</a></div>';
    $("picker").hidden = false;
    $("picker").onclick = (e) => {
      const card = e.target.closest(".card")?.dataset;
      // Nothing to compare yet, so it opens where experiments are added.
      if (card) "empty" in card ? location.assign("/public/batch.html?id=" + card.id) : go(card.id);
    };
  }
  function enter() {
    chosen = new URLSearchParams(location.search).get("id");
    $("group").innerHTML = "";
    open = said = null;
    why.clear();
    chart.clear();
    map.clear();
    mapped = null;
    return chosen ? load() : pick();
  }
  function go(id) {
    history.pushState(null, "", id ? "?id=" + id : location.pathname);
    return enter();
  }

  // --- the comparison --------------------------------------------------------

  // While the line is dragged: one question at a time, always with the newest limit.
  let asking = false, again = false;
  async function follow() {
    again = asking;
    if (asking) return;
    asking = true;
    await load(true);
    asking = false;
    if (again) follow();
  }
  // What the shown map was made from.
  let mapped = null;
  function renew() {
    mapped = null;
    return load();
  }
  async function load(moving = false) {
    if (!chosen) return;
    clearTimeout(clock);
    if (LIMITS.some((id) => !$(id).checkValidity())) return say("目标需要大于 0，达标比例最多 100%。", true);
    try {
      localStorage.setItem(STORE, JSON.stringify({ ...Object.fromEntries(LIMITS.map((id) => [id, $(id).value])), per_card: perCard ? "1" : "", view }));
    } catch {}
    // The map does not depend on the two limits, so it stays while only they change.
    const basedOn = JSON.stringify([chosen, perCard, $("share").value, $("gpus").value]);
    const body = { collection: chosen, per_card: perCard, map: mapped !== basedOn };
    for (const key of LIMITS) if ($(key).value) body[key] = Number($(key).value) / (key === "share" ? 100 : 1);
    const turn = ++asked;
    const before = $("group").selectedOptions[0]?.dataset.key;
    let reply;
    try {
      reply = await ask(body);
    } catch (e) {
      if (turn !== asked) return;
      $("back").hidden = false;
      return say(e.message, true);
    }
    if (turn !== asked || !reply) return;
    data = reply;
    data.mapped = body.map;
    mapped = basedOn;
    // New runs can bring a baseline or a trace.
    if (data.collection.waiting) why.clear();
    const c = data.collection;
    $("picker").hidden = true;
    $("back").hidden = $("goal").hidden = false;
    $("title").textContent = c.name;
    document.title = "VAP · " + c.name;
    $("about").textContent = short(c.model) + " · " + c.host;
    $("edit").hidden = $("subview").hidden = false;
    $("make").hidden = true;
    $("toBatch").href = "/public/batch.html?id=" + c.id;
    $("edit").href = "/public/batch.html?id=" + c.id + "&add=1";
    syncPresets();
    say(!data.groups.length ? "还没有能比较的结果。" : c.waiting ? "还有 " + c.waiting + " 次没跑" + (c.state === "running" ? "，跑完会自动更新。" : "。") : "");
    $("scope").hidden = data.groups.length < 2;
    $("group").innerHTML = data.groups
      .map((g, i) => {
        const key = JSON.stringify([g.differs, g.input, g.output]);
        const text = [[...new Set(g.points.map((p) => p.parallel))].join(" / "), g.points.length + " 个配置", differs(g).join("，")].filter(Boolean).join(" · ");
        return `<option value="${i}" data-key="${esc(key)}" ${key === before ? "selected" : ""} title="${esc(differs(g).join("\n"))}">${esc(text)}</option>`;
      })
      .join("");
    show(moving === true);
    if (c.waiting && c.state === "running") clock = setTimeout(renew, 15000);
  }

  $("goal").onsubmit = (e) => {
    e.preventDefault();
    load();
  };
  function syncPresets() {
    const nowPair = $("ttft_s").value + "," + $("tpot_ms").value;
    for (const b of $("presets").children) b.setAttribute("aria-pressed", String(b.dataset.preset === nowPair));
  }
  $("presets").onclick = (e) => {
    const pair = e.target.dataset?.preset;
    if (!pair) return;
    const [ttft, tpot] = pair.split(",");
    $("ttft_s").value = ttft;
    $("tpot_ms").value = tpot;
    syncPresets();
    load();
  };
  for (const id of LIMITS)
    $(id).oninput = () => {
      syncPresets();
      clearTimeout(timer);
      timer = setTimeout(load, 350);
    };
  function level(share) {
    $("share").value = share;
    for (const b of $("percentile").children) b.setAttribute("aria-pressed", String(b.dataset.share === String(share)));
  }
  $("percentile").onclick = (e) => {
    if (!e.target.dataset.share) return;
    level(e.target.dataset.share);
    load();
  };
  $("view").onclick = (e) => {
    if (!e.target.dataset.view) return;
    view = e.target.dataset.view;
    load();
  };
  function basis(next) {
    perCard = next;
    for (const b of $("basis").children) b.setAttribute("aria-pressed", String(Boolean(b.dataset.card) === perCard));
  }
  $("basis").onclick = (e) => {
    if (!e.target.dataset || !("card" in e.target.dataset)) return;
    basis(Boolean(e.target.dataset.card));
    load();
  };
  $("defaults").onclick = () => {
    for (const id of LIMITS) $(id).value = $(id).defaultValue;
    level(90);
    basis(true);
    load();
  };
  $("points").onmouseover = (e) => light(Number(e.target.closest("[data-at]")?.dataset.at ?? -1));
  $("points").onmouseleave = () => light(-1);
  $("tpot_ms").onfocus = () => chart.focus(true);
  $("tpot_ms").onblur = () => chart.focus(false);
  $("points").onclick = (e) => {
    const run = e.target.closest("tr[data-run]")?.dataset.run;
    if (run) explain(run);
  };
  $("points").onkeydown = (e) => {
    if ((e.key !== "Enter" && e.key !== " ") || !e.target.dataset.run) return;
    e.preventDefault();
    explain(e.target.dataset.run);
  };
  $("back").onclick = () => go(null);
  $("group").onchange = () => {
    chart.clear();
    map.clear();
    renew();
  };
  const resize = () => data?.groups.length && (now === "map" ? map : chart).resize();
  window.addEventListener("vap:language", resize);
  window.onpopstate = enter;
  const watch = new ResizeObserver(resize);
  for (const id of ["map", "frontier"]) watch.observe($(id));
  basis(true);
  level(90);
  try {
    const saved = JSON.parse(localStorage.getItem(STORE)) || {};
    for (const id of LIMITS) if (id in saved) $(id).value = saved[id];
    if ("per_card" in saved) basis(saved.per_card === "1");
    level(["50", "90", "99"].includes($("share").value) ? $("share").value : 90);
    if (saved.view === "front") view = "front";
  } catch {}
  window.vapPage = () => ({
    page: "并行配置推荐",
    collection: data?.collection,
    selected_run: open,
    limits: { ...Object.fromEntries(LIMITS.map((id) => [id, $(id).value])), per_card: perCard },
  });
  enter();
})();
