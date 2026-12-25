// The same call on every rank of one run, side by side.
const kernelGap = (() => {
  // A local group is bounded by the same two joins. Ambiguous streams
  // remain visible as individual calls.
  function catalog(graph) {
    const groups = new Map(),
      locations = new Map();
    if (!graph?.edges) return { list: [], locations };
    const lanes = new Map();
    graph.edges.forEach((e, edge) => {
      const buckets = new Map();
      e.events.forEach((x, slot) => {
        if (x[2] === "comm") return;
        const key = x[1] + "/" + x[2];
        if (!buckets.has(key)) buckets.set(key, []);
        buckets.get(key).push({ e, x, edge, slot });
      });
      for (const [key, calls] of buckets) {
        const local = [e.src, e.dst, key, e.rank].join("/");
        if (!lanes.has(local)) lanes.set(local, []);
        lanes.get(local).push(calls);
      }
    });
    for (const sets of lanes.values())
      for (const calls of sets) {
        calls.forEach((item, i) => {
          const { e, x, edge, slot } = item;
          const key = [
            e.src,
            e.dst,
            x[1],
            x[2],
            calls.length,
            i,
            sets.length === 1 ? "" : edge,
          ].join("/");
          const name = graph.names[x[1]],
            kind = x[2],
            signature = JSON.stringify([name, kind]);
          if (!groups.has(key))
            groups.set(key, {
              name,
              kind,
              signature,
              node: e.dst,
              items: [],
              index: i + 1,
            });
          const row = groups.get(key);
          row.items.push(item);
          locations.set(edge + "/" + slot, row);
        });
      }
    const list = [...groups.values()];
    for (const r of list) {
      r.items.sort((a, b) => a.e.rank - b.e.rank);
      r.max = Math.max(...r.items.map((v) => v.x[3]));
      r.min = Math.min(...r.items.map((v) => v.x[3]));
      r.spread = r.max - r.min;
    }
    return { list, locations };
  }

  let state, calls;
  const us = (n) => (n == null ? "—" : f(n, 2) + " μs");
  function reset() {
    state = {
      edge: null,
      slot: null,
      query: "",
      signature: null,
      order: "spread",
      back: 0,
    };
    calls = null;
  }
  function open(edge, slot) {
    Object.assign(state, {
      edge,
      slot,
      query: "",
      pinned: true,
      fromEvent: true,
    });
    if (tab !== 8) state.back = tab;
    openTab(8);
  }
  function restore(s) {
    Object.assign(state, {
      edge: s.edge,
      slot: s.slot,
      signature: null,
      query: "",
      fromEvent: s.edge != null,
    });
  }
  function collectives(graph) {
    const result = [];
    graph?.nodes?.forEach((n, node) => {
      if (!n.op || n.incoming.length < 2) return;
      const items = n.incoming
        .map((edge) => {
          const e = graph.edges[edge];
          return {
            e,
            edge,
            slot: null,
            x: [e.comm, null, "comm", e.duration, e.gap],
          };
        })
        .sort((a, b) => a.e.rank - b.e.rank);
      if (!items.every((i) => i.x[0] != null && Number.isFinite(i.x[3])))
        return;
      const max = Math.max(...items.map((i) => i.x[3])),
        min = Math.min(...items.map((i) => i.x[3]));
      result.push({
        kind: "comm",
        name: n.op + " #" + n.ordinal,
        signature: n.op,
        node,
        items,
        min,
        max,
        spread: max - min,
      });
    });
    return result;
  }
  function showCommunication(r, item, body, g, choose) {
    const { e, x, edge } = item,
      n = g.nodes[r.node];
    const late = r.items.filter((i) => i.e.wait === 0);
    const latest = late[0],
      slot = latest?.e.events.findLastIndex((v) => v[2] !== "comm");
    const scale = Math.max(0.001, r.max);
    const note =
      r.spread > 0
        ? "组内时长差 " +
          us(r.spread) +
          "。模型最晚到达 " +
          late.map((i) => "R" + i.e.rank).join(" / ") +
          "，先检查其上游调用。"
        : "各卡耗时一致，优先核实消息大小、通信算法和链路。";
    const peer = D.timeline.b.peers?.find((p) =>
      p.members.some((m) => m.rank === e.rank && m.event_id === x[0]),
    );
    const name = peer?.members.find((m) => m.rank === e.rank)?.kernel || r.name;
    body.innerHTML = `<div class="row kgMeta"><b>${esc(r.name)} · ${r.items.length} Rank</b><span class="ml">${n.inferred ? "拓扑推断" : "已记录组"} · 组内时长差 ${us(r.spread)}</span></div>
      <div class="kgSelection"><h3>${esc(name)}</h3><div class="row kgActions"><button id="kgExplain">通信归因</button><button id="kgSource">源事件 ↗</button></div></div>
      <div class="kgRows"><div class="kgRow"><span>Rank</span><span>流 / 事件</span><span>通信 · μs</span><span>比最快</span><span>预计等待</span></div>
      ${r.items.map((i) => `<button class="kgRow" data-lane-id="${i.edge}" aria-pressed="${i === item}"><b>R${i.e.rank}</b><span>S${esc(i.e.stream)} / #${i.x[0]}</span><span class="kgBar"><i style="width:${(100 * i.x[3]) / scale}%"></i><b>${f(i.x[3])}</b></span><span>${sign(i.x[3] - r.min)}</span><span>${f(i.e.wait)}</span></button>`).join("")}</div>
      <div id="kgWhy" hidden><p>${esc(note)}</p>
      <p>将组内最短耗时作为传输代理。额外时长也可能包含拥塞或算法差异。与依赖图推算等待的最大分歧 ${us(n.wait_difference_us)}。</p>
      ${slot >= 0 ? '<button id="kgUp">检查 R' + latest.e.rank + " 的同流前驱 ↗</button>" : ""}
      <button id="kgSync">查看同步路径 ↗</button></div>`;
    const rows = [
      ["运行", payload.target_run],
      ["通信组", n.inferred ? "推断" : "已记录"],
      ["组内最短", us(r.min)],
      ["同组时长差", us(r.spread)],
      ["模型等待", us(e.wait)],
    ];
    for (const i of r.items)
      rows.push(["R" + i.e.rank + " · #" + i.x[0], us(i.x[3])]);
    const rec = record(
      r.name,
      "R" + e.rank + " · S" + e.stream + " · #" + x[0],
      rows,
      note + " 组内时长差不能直接视为等待或收益。",
      {
        s: "b",
        rank: e.rank,
        eventID: x[0],
        value: us(x[3]),
        gapState: { edge, slot: null },
      },
    );
    viewDefault = rec;
    inspect(rec);
    for (const btn of body.querySelectorAll("[data-lane-id]"))
      btn.onclick = () => choose(+btn.dataset.laneId);
    $("kgExplain").onclick = () => {
      $("kgWhy").hidden = !$("kgWhy").hidden;
      if (!$("kgWhy").hidden) $("kgWhy").scrollIntoView({ block: "nearest" });
    };
    $("kgSource").onclick = () => eventBrowser.open(rec);
    if ($("kgUp")) $("kgUp").onclick = () => open(latest.edge, slot);
    $("kgSync").onclick = () =>
      criticalView.open("b", { node: r.node, edge, event: null });
  }
  function render(cite = false) {
    const graph = D.timeline?.b?.critical;
    if (!calls) calls = catalog(graph);
    const all = [...calls.list, ...collectives(graph)];
    if (state.fromEvent) {
      const r =
        state.slot == null
          ? all.find(
              (r) =>
                r.kind === "comm" && r.items.some((i) => i.edge === state.edge),
            )
          : calls.locations.get(state.edge + "/" + state.slot);
      state.signature = r?.signature ?? null;
      state.fromEvent = false;
    }
    const list = all.filter((r) => r.signature === state.signature);
    $("canvas").innerHTML = `<div class="block kg">
      <div class="row kgHeader"><button id="kgBack">‹ 返回</button>${list.length ? `<input id="kgSearch" type="search" placeholder="搜索 Kernel 或事件 #ID" aria-label="搜索调用"><select id="kgOrder" aria-label="调用排序"><option value="spread">Rank 差值最大</option><option value="cost">调用耗时最长</option><option value="time">同步点顺序</option></select>` : ""}<span class="ml">代表步 ${(D.timeline.b?.sample_index ?? 0) + 1}</span></div>
      ${
        list.length
          ? `
      <div class="row kgNav"><button id="kgPrev" aria-label="上一调用">‹</button><select id="kgCall" aria-label="选择 Kernel 调用"></select><button id="kgNext" aria-label="下一调用">›</button></div>
      <div id="kgBody"></div>`
          : "<p>没有找到这个调用在其他卡上的对应项。</p>"
      }
      </div>`;
    $("kgBack").onclick = () => openTab(state.back);
    if (!list.length) {
      $("status").textContent = "";
      empty();
      return;
    }
    $("status").textContent =
      "代表步 · " +
      list.length +
      " 组调用　|　点击 Rank 查看详情，等待和路径余量为模型估计";
    const search = $("kgSearch"),
      order = $("kgOrder"),
      select = $("kgCall");
    search.value = state.query;
    order.value = state.order;
    let visible = [];
    function empty() {
      viewDefault = null;
      chosen = null;
      $("inspect").textContent = "暂无可对比的 Kernel 调用。";
    }
    function syncName(r) {
      const n = graph.nodes[r.node];
      return n.op ? n.op + " #" + n.ordinal : "GPU 结束";
    }
    function update(keep) {
      const term = state.query.trim().toLowerCase();
      const score = (r) =>
        ({
          spread: r.spread,
          cost: r.max,
          time: -r.node,
        })[state.order];
      visible = list
        .filter((r) =>
          term.startsWith("#")
            ? r.items.some((i) => "#" + i.x[0] === term)
            : (r.name + " " + r.kind + " " + syncName(r))
                .toLowerCase()
                .includes(term),
        )
        .sort((a, b) => score(b) - score(a));
      select.replaceChildren(
        ...visible.map(
          (r, i) =>
            new Option(
              i +
                1 +
                " / " +
                visible.length +
                "  ·  " +
                syncName(r) +
                "  ·  " +
                us(state.order === "spread" ? r.spread : r.max) +
                "  ·  " +
                r.name.slice(0, 110),
              i,
            ),
        ),
      );
      const prev = keep && calls.locations.get(state.edge + "/" + state.slot);
      const idx = visible.indexOf(prev);
      draw(idx < 0 ? 0 : idx, idx < 0 ? null : state.edge, cite);
      cite = false;
    }
    function draw(index, edge = null, add = false) {
      const r = visible[index],
        body = $("kgBody");
      $("kgPrev").disabled = index <= 0;
      $("kgNext").disabled = index >= visible.length - 1;
      if (!r) {
        body.textContent = "没有匹配的调用。";
        empty();
        return;
      }
      select.selectedIndex = index;
      const item =
        r.items.find((i) => i.edge === edge) ||
        r.items.find((i) => "#" + i.x[0] === state.query.trim()) ||
        r.items.find((i) => i.x[3] === r.max);
      if (add) state.pinned = true;
      state.edge = item.edge;
      state.slot = item.slot;
      if (r.kind === "comm")
        return showCommunication(
          r,
          item,
          body,
          graph,
          (id) => draw(index, id, true),
        );
      const { x, e } = item;
      const span = Math.max(r.max, 0.001),
        n = graph.nodes[r.node];
      const members = new Set(n.incoming.map((k) => graph.edges[k].rank)).size;
      const title = syncName(r);
      const lags = r.items.filter((i) => i.x[3] === r.max);
      const singleLane = r.items.length === 1;
      const note = singleLane
        ? "仅定位到一个成员，无法推断 Rank 差异。"
        : r.spread === 0
          ? "匹配到的调用耗时相同。"
          : "R" +
            lags.map((i) => i.e.rank).join("/R") +
            " 比最快成员多 " +
            us(r.spread) +
            "。" +
            (lags.some((i) => i.e.slack === 0)
              ? "慢调用位于模型关键路径，建议核对工作量和跨流竞争。"
              : "慢调用存在路径余量，局部差异可能被其他工作覆盖。");
      body.innerHTML = `<div class="row kgMeta"><b>${esc(title)} · ${r.items.length} / ${members} Rank</b><span class="ml">${singleLane ? "单个调用" : "Rank 极差 " + us(r.spread)}</span></div>
      <div class="kgSelection"><h3 title="${esc(r.name)}">${esc(r.name)}</h3><div class="row kgActions"><button id="kgInvestigate">Kernel 性能归因 ↗</button><button id="kgPath">关键路径试算</button><button id="kgSource">源事件 ↗</button></div></div>
      <div class="kgRows"><div class="kgRow"><span>Rank</span><span>流 / 事件</span><span>耗时 · μs</span><span>比最快</span><span title="当前同流区间结束后到同步点最晚成员的模型时间差，并非该调用本身造成的等待">${n.op ? "同步等待" : "结束差"}</span></div>
      ${r.items
        .map(
          (
            i,
          ) => `<button class="kgRow" data-lane-id="${i.edge}" aria-pressed="${i === item}"><b>R${i.e.rank}</b><span>S${esc(i.e.stream)} / #${i.x[0]}</span>
      <span class="kgBar"><i style="width:${(100 * i.x[3]) / span}%"></i><b>${f(i.x[3])}</b></span>
      <span>${singleLane ? "—" : sign(i.x[3] - r.min)}</span><span>${f(i.e.wait)}</span></button>`,
        )
        .join("")}</div>
      <p>${esc(note)}</p>
      `;
      const rows = [
        ["运行", payload.target_run],
        ["同步位置", title],
        ["同区间同名序号", r.index],
        ["同流前置间隙", us(x[4])],
        [n.op ? "同步点预计等待" : "模型结束差", us(e.wait)],
        ["路径余量", us(e.slack)],
        ["Rank 极差", singleLane ? "—" : us(r.spread)],
      ];
      for (const v of r.items)
        rows.push(["R" + v.e.rank + " · #" + v.x[0], us(v.x[3])]);
      const rec = record(
        r.name,
        "R" + e.rank + " · S" + e.stream + " · #" + x[0],
        rows,
        note +
          " 按同一同步区间内同名、同类、同次数、同序号匹配。调用耗时差不等于可回收的端到端时间。",
        {
          s: "b",
          rank: e.rank,
          eventID: x[0],
          value: us(x[3]),
          gapState: { edge: item.edge, slot: item.slot },
        },
      );
      viewDefault = rec;
      inspect(rec);
      for (const btn of body.querySelectorAll("[data-lane-id]"))
        btn.onclick = () => draw(index, +btn.dataset.laneId, true);
      $("kgSource").onclick = () => eventBrowser.open(rec);
      $("kgPath").onclick = () =>
        criticalView.open("b", {
          node: r.node,
          edge: item.edge,
          event: item.slot,
        });
      $("kgInvestigate").onclick = () =>
        signals.investigate({
          ...rec,
          gapContext: { spread: r.spread, slack: e.slack },
        });
      if (
        !payload.trace_versions?.b ||
        payload.archive ||
        (!D.diagnostics?.b && !payload.comparison.b.topology)
      ) {
        $("kgInvestigate").disabled = true;
        $("kgInvestigate").textContent = "归因需完整 Trace";
      }
    }
    $("kgPrev").onclick = () => draw(select.selectedIndex - 1, null, true);
    $("kgNext").onclick = () => draw(select.selectedIndex + 1, null, true);
    search.oninput = () => {
      state.pinned = false;
      state.query = search.value;
      update(false);
    };
    select.onchange = () => draw(select.selectedIndex, null, true);
    order.onchange = () => {
      state.pinned = false;
      state.order = order.value;
      update(false);
    };
    update(true);
  }
  if (typeof module !== "undefined")
    module.exports = { catalog, collectives };
  return { open, reset, restore, render };
})();
