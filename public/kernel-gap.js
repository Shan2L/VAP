// Keep phase averages, individual trace calls, and ROI measurements separate.
const kernelGap = (() => {
  function scaling(pair, phase) {
    const c = pair?.comparison,
      d = c?.phases[phase],
      seq = d?.sequences_per_step;
    const no = (reason) => ({ reason });
    if (!pair || pair.single)
      return no("选择卡数更少的校准运行后，可查看理想扩展。");
    if (!d) return no("两次运行没有共同阶段。");
    if (pair.comparison_issues?.length)
      return no("采集条件不可比 · " + pair.comparison_issues.join(" / "));
    if (
      ![c.a, c.b].every(
        (x) =>
          x?.topology?.tp === x?.gpus &&
          x.gpus > 0 &&
          ["pp", "dp", "ep"].every((k) => (x.topology[k] ?? 1) === 1),
      )
    )
      return no("当前参考仅支持纯 TP，混合并行只显示实测。");
    if (c.mode !== "scaling" || c.a.gpus >= c.b.gpus)
      return no("请用卡数更少的运行校准，单卡可用。");
    if (!seq || !(seq.a > 0) || seq.a !== seq.b)
      return no("活跃序列不一致或缺失，暂停理想扩展计算。");
    if (!d.pillars?.ideal) return no("缺少归因数据，请重新解析。");
    return {
      factor: c.a.gpus / c.b.gpus,
      d,
      base: c.a.run,
      size: c.a.gpus,
      target: c.b.gpus,
    };
  }

  // A local group is bounded by the same two joins. Ambiguous streams
  // remain visible as individual calls. The cross-TP index is stricter.
  function catalog(graph) {
    const groups = new Map(),
      byName = new Map(),
      locations = new Map();
    if (!graph?.edges) return { list: [], locations, byName };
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
          if (!byName.has(signature)) byName.set(signature, new Map());
          const ranks = byName.get(signature);
          if (!ranks.has(e.rank)) ranks.set(e.rank, []);
          ranks.get(e.rank).push(item);
        });
      }
    for (const ranks of byName.values())
      for (const items of ranks.values()) {
        items.sort((a, b) => a.edge - b.edge || a.slot - b.slot);
        if (items.every((v) => v.e.stream === items[0].e.stream))
          items.forEach((v, i) => (v.order = i));
      }
    const list = [...groups.values()];
    for (const r of list) {
      r.items.sort((a, b) => a.e.rank - b.e.rank);
      r.max = Math.max(...r.items.map((v) => v.x[3]));
      r.min = Math.min(...r.items.map((v) => v.x[3]));
      r.spread = r.max - r.min;
    }
    return { list, locations, byName };
  }

  function calibrate(calls, base, model, fixed = new Set()) {
    for (const r of calls.list) {
      r.ideal = null;
      if (
        !model.factor ||
        r.name.length >= 512 ||
        (!fixed.has(r.signature) && !["gemm", "attention"].includes(r.kind))
      )
        continue;
      const left = base.byName.get(r.signature),
        right = calls.byName.get(r.signature);
      if (
        left?.size !== model.size ||
        right.size !== model.target ||
        r.items.length !== model.target
      )
        continue;
      const order = r.items[0].order,
        count = right.values().next().value.length;
      if (
        order == null ||
        !r.items.every((i) => i.order === order) ||
        ![...left.values(), ...right.values()].every(
          (xs) => xs.length === count && xs[order]?.order === order,
        )
      )
        continue;
      r.ideal =
        ((fixed.has(r.signature) ? 1 : model.factor) *
          [...left.values()].reduce((n, xs) => n + xs[order].x[3], 0)) /
        left.size;
    }
  }

  let state, calls, model;
  const us = (n) => (n == null ? "—" : f(n, 2) + " μs");
  const delta = (n) => sign(n, 2) + " μs";
  function reset() {
    state = {
      edge: null,
      slot: null,
      query: "",
      section: null,
      signature: null,
      fixed: new Set(),
      links: new Map(),
      order: "spread",
      base: "",
      busy: false,
      error: "",
    };
    calls = null;
    model = null;
  }
  function open(edge, slot) {
    Object.assign(state, {
      edge,
      slot,
      query: "",
      pinned: true,
      fromEvent: true,
    });
    openTab(8);
  }
  function restore(s) {
    Object.assign(state, {
      edge: s.edge,
      slot: s.slot,
      section: s.section ?? null,
      signature: null,
      query: "",
      fromEvent: s.edge != null,
    });
  }
  async function loadBase(value) {
    if (state.busy) return;
    state.base = value;
    state.error = "";
    model = null;
    if (!value) {
      render();
      return;
    }
    const old = state,
      target = payload;
    state.busy = true;
    render();
    try {
      const pair = await loadJSON("/api/analysis/compare", {
        workspace: true,
        base_run: value,
        target_run: target.target_run,
        ...($("depth").value ? { num_layers: Number($("depth").value) } : {}),
      });
      if (state !== old || payload !== target) return;
      if (
        pair.target_run !== target.target_run ||
        pair.base_run !== value ||
        !pair.trace_versions?.b ||
        pair.trace_versions.b !== target.trace_versions?.b
      )
        throw Error("目标 Trace 已变化，请重新分析。");
      model = scaling(pair, $("phase").value);
      if (model.factor) {
        const current = D.timeline.b,
          compared = model.d.timeline.b;
        if (
          compared?.sample_index !== current?.sample_index ||
          compared?.window_us !== current?.window_us
        )
          throw Error("代表步已变化，请重新分析。");
        state.order = "gap";
        if (!state.query && !state.pinned) state.edge = state.slot = null;
      }
    } catch (e) {
      old.error = e.message;
      model = null;
    } finally {
      old.busy = false;
      if (old === state && payload === target && tab === 8) render();
    }
  }

  // bytes is the full tensor per collective (the gathered output for AG).
  function ringTime(op, ranks, params) {
    if (
      !params ||
      !Number.isSafeInteger(ranks) ||
      ranks < 2 ||
      !["all_reduce", "all_gather", "reduce_scatter"].includes(op)
    )
      return null;
    const { bytes, alpha, gbps } = params;
    if (
      !Number.isSafeInteger(bytes) ||
      bytes < 1 ||
      !Number.isFinite(alpha) ||
      alpha < 0 ||
      !Number.isFinite(gbps) ||
      gbps <= 0
    )
      return null;
    const passes = op === "all_reduce" ? 2 : 1;
    const time = passes * (ranks - 1) * (alpha + bytes / ranks / (1000 * gbps));
    return Number.isFinite(time) && time > 0 ? time : null;
  }
  function collectives(graph, params) {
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
        ideal: ringTime(n.op, items.length, params.get(node)),
      });
    });
    return result;
  }
  function summarize(rows, nranks) {
    let actual = 0,
      matched = 0,
      ideal = 0,
      covered = 0;
    for (const r of rows) {
      const t = r.items.reduce((s, v) => s + v.x[3], 0) / nranks;
      actual += t;
      if (r.ideal == null) continue;
      covered++;
      matched += t;
      ideal += (r.ideal * r.items.length) / nranks;
    }
    return {
      actual,
      covered,
      matched,
      ideal: covered ? ideal : null,
      gap: covered ? matched - ideal : null,
    };
  }
  const sections = {
    fixed: "固定开销",
    compute: "计算",
    comm: "通信",
    unknown: "待确认",
  };
  function category(r) {
    if (r.kind === "comm") return "comm";
    if (state.fixed.has(r.signature)) return "fixed";
    return ["gemm", "attention"].includes(r.kind) ? "compute" : "unknown";
  }
  function groupsOf(rows, fn) {
    const groups = new Map();
    for (const r of rows) {
      const key = fn(r);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(r);
    }
    return groups;
  }
  function navigate(section = null, signature = null) {
    Object.assign(state, {
      section,
      signature,
      query: "",
      edge: null,
      slot: null,
      pinned: false,
      order: "gap",
    });
    render();
    $("canvas").scrollTop = 0;
  }
  function bucketView(all, nranks) {
    const box = $("kgBuckets"),
      section = state.section;
    const rows = section ? all.filter((r) => category(r) === section) : all;
    const groups = section
      ? groupsOf(rows, (r) => r.signature)
      : new Map(
          Object.keys(sections).map((k) => [
            k,
            all.filter((r) => category(r) === k),
          ]),
        );
    const entries = [...groups].map(([key, rs]) => ({
      key,
      rs,
      name: section ? (section === "comm" ? key : rs[0].name) : sections[key],
      ...summarize(rs, nranks),
    }));
    if (section)
      entries.sort(
        (a, b) =>
          (b.gap ?? -Infinity) - (a.gap ?? -Infinity) || b.actual - a.actual,
      );
    const high = Math.max(
      1,
      ...entries.map((x) => Math.max(x.actual, x.ideal || 0)),
    );
    const hint = {
      fixed:
        "固定项按校准运行的同次调用时长对照，卡数变化不缩短它。可在此恢复自动分类。",
      compute:
        "同名同类且各 Rank 单流调用次数一致的 GEMM 和 Attention，按全步调用序号对齐。请核实分片、形状和负载。",
      comm: "点击通信类型选择具体同步点。按该次消息量和链路参数估算 Ring 传输，理想等待取零。未填参数的通信只展示实测。",
      unknown:
        "这些调用的切分方式未知。确认各卡工作量不随 TP 改变后，可将同名同类调用标为固定开销。",
    };
    box.innerHTML = `<p>${section ? hint[section] : "先确认固定开销，再查看计算和通信偏差。点击分类查看具体调用。"}</p>
      <div class="kgSummary"><div class="kgEntry kgTitle"><span>${section ? "名称" : "类别"}</span><span>组内实测</span><span>可比组</span><span>可比实测</span><span>理想</span><span>偏差</span>${section && section !== "comm" ? "<span>规则</span>" : ""}</div>
      ${entries
        .map(
          (v, i) => `<div class="kgEntry">
      <button class="kgName" data-bucket="${i}" ${v.rs.length ? "" : "disabled"} title="${esc(v.name)}">${esc(v.name)}${v.rs.length ? "　›" : ""}</button>
      <span class="kgMeter" style="--extent:${(100 * v.actual) / high}%">${f(v.actual)}</span><span>${v.covered} / ${v.rs.length}</span>
      <span>${v.covered ? f(v.matched) : "—"}</span><span>${v.covered ? f(v.ideal) : "—"}</span>
      <b class="${v.gap > 0 ? "kgOver" : ""}">${v.covered ? sign(v.gap) : "—"}</b>
      ${section && section !== "comm" ? `<button data-rule="${i}" ${v.name.length >= 512 ? 'disabled title="名称被截断，不能批量设定"' : ""}>${section === "fixed" ? "恢复" : "设为固定"}</button>` : ""}</div>`,
        )
        .join("")}
      </div>
      <p>代表步 · μs / 卡。偏差 = 可比实测 − 同组参考。各流按调用累加，含重叠，不代表端到端步时或收益。</p>
      ${!section && (D.timeline.b.critical.summary?.fixed_comm || D.timeline.b.critical.summary?.skipped) ? "<p>未纳入分组的通信 " + (D.timeline.b.critical.summary.fixed_comm || 0) + " 个，另有 " + (D.timeline.b.critical.summary.skipped || 0) + " 个事件缺失或不完整。</p>" : ""}
      ${!section ? `<div class="kgRules"><b>固定开销 · ${state.fixed.size} 个名称</b><button id="kgRules">设置固定项</button><span>仅对当前运行和阶段生效</span></div>` : ""}`;
    if ($("kgRules")) $("kgRules").onclick = () => navigate("rules");
    for (const b of box.querySelectorAll("[data-bucket]:not(:disabled)")) {
      b.parentElement.onclick = (event) => {
        if (!event.target.closest("button")) b.click();
      };
      b.onclick = () => {
        const v = entries[+b.dataset.bucket];
        if (section) navigate(section, v.key);
        else navigate(v.key);
      };
    }
    for (const b of box.querySelectorAll("[data-rule]"))
      b.onclick = () => {
        const key = entries[+b.dataset.rule].key;
        if (state.fixed.has(key)) state.fixed.delete(key);
        else state.fixed.add(key);
        navigate(null);
      };
    const rec = record(
      section ? sections[section] : "扩展偏差",
      payload.target_run + " · 代表步",
      [
        ["校准运行", model.base || "未校准"],
        ["已固定名称", state.fixed.size],
        ...entries
          .slice(0, 12)
          .map((v) => [
            v.name,
            us(v.actual) + " · 偏差 " + (v.covered ? delta(v.gap) : "—"),
          ]),
      ],
      "同组对照，只计算具备参考的调用。固定项保留校准值，计算按 TP 比例缩放，通信需单独定标。",
      { gapState: { section } },
    );
    viewDefault = rec;
    if (!chat) inspect(rec);
  }

  function fixedEditor(rows) {
    const box = $("kgBuckets"),
      groups = [...groupsOf(rows, (r) => r.signature)];
    box.innerHTML = `<p>勾选已确认工作量固定的 Kernel。将同名同类调用按校准值 × 1 处理，其他未知项不参与理想计算。</p>
    <div class="row kgRules"><input id="kgRuleSearch" type="search" placeholder="筛选 Kernel" aria-label="筛选固定项"><button id="kgApply">应用固定项</button></div>
    <div id="kgRuleList">${groups.map(([key, rs], i) => `<label><input type="checkbox" value="${i}" ${state.fixed.has(key) ? "checked" : ""} ${rs[0].name.length >= 512 ? "disabled" : ""}><span>${esc(rs[0].name)}</span><small>${esc(rs[0].kind)} · ${rs.length} 组</small></label>`).join("")}</div>`;
    $("kgRuleSearch").oninput = (e) => {
      for (const l of $("kgRuleList").children)
        l.hidden = !l.textContent
          .toLowerCase()
          .includes(e.target.value.toLowerCase());
    };
    $("kgApply").onclick = () => {
      state.fixed = new Set(
        [...box.querySelectorAll("input:checked")].map(
          (b) => groups[+b.value][0],
        ),
      );
      navigate();
    };
    viewDefault = null;
    if (!chat) {
      chosen = null;
      $("inspect").textContent =
        "若切分方式未知，请保留在待确认。名称被截断时不提供批量规则。";
    }
  }
  function showCommunication(r, item, body, g, choose, cite) {
    const { e, x, edge } = item,
      n = g.nodes[r.node],
      params = state.links.get(r.node);
    const ideal = r.ideal;
    const late = r.items.filter((i) => i.e.wait === 0);
    const latest = late[0],
      slot = latest?.e.events.findLastIndex((v) => v[2] !== "comm");
    const scale = Math.max(0.001, ideal || 0, r.max);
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
    const sizeLabel = n.op === "all_gather" ? "聚合后字节" : "完整输入字节";
    const name = peer?.members.find((m) => m.rank === e.rank)?.kernel || r.name;
    const decomposition =
      ideal == null
        ? "未设置传输参考，仅比较组内时长与到达差。"
        : "R" +
          e.rank +
          " 偏差 " +
          delta(x[3] - ideal) +
          " = 最短传输代理偏差 " +
          delta(r.min - ideal) +
          " + 成员额外时长 " +
          us(x[3] - r.min) +
          "。";
    body.innerHTML = `<div class="row kgMeta"><b>${esc(r.name)} · ${r.items.length} Rank</b><span class="ml">${n.inferred ? "拓扑推断" : "已记录组"} · 理想传输 ${us(ideal)}</span></div>
      <div class="kgSelection"><h3>${esc(name)}</h3><div class="row kgActions"><button id="kgExplain">通信归因</button><button id="kgSource">源事件 ↗</button></div></div>
      <form class="kgLink"><label>${sizeLabel}<input name="bytes" type="number" required min="1" value="${params?.bytes ?? ""}"></label><label>每步延迟 μs<input name="alpha" required type="number" min="0" step="any" value="${params?.alpha ?? ""}"></label><label>链路 GB/s<input name="gbps" type="number" min="0" step="any" required value="${params?.gbps ?? ""}"></label><button>应用 Ring 参考</button>${params ? '<button type="button" id="kgRemove">清除</button>' : ""}</form>
      <p id="kgHint">仅用于当前同步点。按 Ring、无排队估算，传输与等待分别核对。</p>
      <div class="kgRows"><div class="kgRow"><span>Rank</span><span>流 / 事件</span><span>通信 · μs</span><span>偏差</span><span>预计等待</span></div>
      ${r.items.map((i) => `<button class="kgRow" data-lane-id="${i.edge}" aria-pressed="${i === item}"><b>R${i.e.rank}</b><span>S${esc(i.e.stream)} / #${i.x[0]}</span><span class="kgBar"><i style="width:${(100 * i.x[3]) / scale}%"></i>${ideal == null ? "" : '<em style="left:' + (100 * ideal) / scale + '%"></em>'}<b>${f(i.x[3])}</b></span><span>${ideal == null ? "—" : sign(i.x[3] - ideal)}</span><span>${f(i.e.wait)}</span></button>`).join("")}</div>
      <div id="kgWhy" hidden><p>${esc(decomposition)} ${esc(note)}</p>
      <p>将组内最短耗时作为传输代理。额外时长也可能包含拥塞或算法差异。与依赖图推算等待的最大分歧 ${us(n.wait_difference_us)}。结合代理偏差核查实际带宽与分块策略。</p>
      ${slot >= 0 ? '<button id="kgUp">检查 R' + latest.e.rank + " 的同流前驱 ↗</button>" : ""}
      <button id="kgSync">查看同步路径 ↗</button></div>`;
    const rows = [
      ["运行", payload.target_run],
      ["通信组", n.inferred ? "推断" : "已记录"],
      ["组内最短", us(r.min)],
      ["同组时长差", us(r.spread)],
      ["模型等待", us(e.wait)],
    ];
    if (params)
      rows.push(
        [sizeLabel, params.bytes],
        ["单步延迟", us(params.alpha)],
        ["带宽", params.gbps + " GB/s"],
        ["Ring 理想时间", us(ideal)],
        ["偏差", delta(x[3] - ideal)],
      );
    for (const i of r.items)
      rows.push(["R" + i.e.rank + " · #" + i.x[0], us(i.x[3])]);
    const rec = record(
      r.name,
      "R" + e.rank + " · S" + e.stream + " · #" + x[0],
      rows,
      decomposition + note + " 组内时长差不能直接视为等待或收益。",
      {
        s: "b",
        rank: e.rank,
        eventID: x[0],
        value: us(x[3]),
        gapState: { edge, slot: null },
      },
    );
    viewDefault = rec;
    if (cite) pick(rec);
    else if (!chat) inspect(rec);
    body.querySelector("form").onsubmit = (ev) => {
      ev.preventDefault();
      const data = Object.fromEntries(
        [...new FormData(ev.target)].map(([k, v]) => [k, Number(v)]),
      );
      if (ringTime(n.op, r.items.length, data) == null) {
        $("kgHint").textContent = "请输入有效字节数、非负延迟和正带宽。";
        return;
      }
      state.links.set(r.node, data);
      render();
    };
    if ($("kgRemove"))
      $("kgRemove").onclick = () => {
        state.links.delete(r.node);
        render();
      };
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
    const single = payload.single;
    if (!model) model = scaling(payload, $("phase").value);
    const baseline = catalog(model.d?.timeline?.a?.critical);
    calibrate(calls, baseline, model, state.fixed);
    const all = [...calls.list, ...collectives(graph, state.links)];
    if (state.fromEvent) {
      const r =
        state.slot == null
          ? all.find(
              (r) =>
                r.kind === "comm" && r.items.some((i) => i.edge === state.edge),
            )
          : calls.locations.get(state.edge + "/" + state.slot);
      state.section = r ? category(r) : null;
      state.signature = r?.signature ?? null;
      state.fromEvent = false;
    }
    const anchor = runList.find((x) => x.run_dir === payload.target_run);
    const options = runList.filter(
      (x) =>
        x.run_dir !== payload.target_run &&
        x.compare !== false &&
        anchor?.compare !== false &&
        (!anchor?.baselines || anchor.baselines.includes(x.run_dir)),
    );
    const msg = state.busy
      ? "正在核对校准运行与目标 Trace…"
      : state.error ||
        (single && !options.length
          ? "当前运行没有可配对的校准 Trace，仅展示实测。"
          : model.reason);
    const list = all.filter(
        (r) => category(r) === state.section && r.signature === state.signature,
      ),
      count = list.filter((r) => r.ideal != null).length;
    $("canvas").innerHTML = `<div class="block kg">
      <div class="row kgHeader">${list.length ? `<input id="kgSearch" type="search" placeholder="搜索 Kernel 或事件 #ID" aria-label="搜索调用"><select id="kgOrder" aria-label="调用排序"><option value="spread">Rank 差值最大</option><option value="cost">调用耗时最长</option>${count ? '<option value="gap">超出理想最多</option>' : ""}<option value="time">同步点顺序</option></select>` : ""}${single && options.length ? '<select id="kgBase" class="ml" aria-label="选择校准运行"></select>' : ""}</div>
      <div class="kgTrail"><button id="kgHome">扩展总览</button>
      ${state.section ? '<span>›</span><button id="kgSection">' + (sections[state.section] || "设置固定项") + "</button>" : ""}
      ${state.signature ? "<span>›　调用详情</span>" : ""}
      <span class="ml">${model.factor ? "TP" + model.size + " → TP" + model.target + " · 校准 " + esc(model.base) : "代表步 " + ((D.timeline.b?.sample_index ?? 0) + 1)}</span></div>
      ${msg && (!list.length || state.busy || state.error || state.base) ? '<p role="status">' + esc(msg) + "</p>" : ""}
      ${
        list.length
          ? `
      <div class="row kgNav"><button id="kgPrev" aria-label="上一调用">‹</button><select id="kgCall" aria-label="选择 Kernel 调用"></select><button id="kgNext" aria-label="下一调用">›</button></div>
      <div id="kgBody"></div>`
          : '<div id="kgBuckets"></div>'
      }
      </div>`;
    if ($("kgBase")) {
      const sel = $("kgBase");
      sel.add(new Option("选择校准运行…", ""));
      for (const x of options)
        sel.add(
          new Option(
            [x.parallel, x.run_dir].filter(Boolean).join(" · "),
            x.run_dir,
          ),
        );
      sel.value = state.base;
      sel.disabled = state.busy;
      sel.onchange = () => loadBase(sel.value);
    }
    $("kgHome").onclick = () => navigate();
    if ($("kgSection")) $("kgSection").onclick = () => navigate(state.section);
    if (!list.length) {
      $("status").textContent =
        "仅作归因 · 固定项 × 1，计算按可比 TP 缩放，通信按指定 Ring 参数估算。无可比参考显示 —";
      if (!all.length) {
        $("kgBuckets").textContent =
          "缺少代表步调用，请检查 Trace 和 Stream 信息。";
        empty();
      } else if (state.section === "rules") fixedEditor(calls.list);
      else bucketView(all, D.timeline.b.ranks.length);
      return;
    }
    $("status").textContent =
      "代表步 · " +
      list.length +
      " 组调用 · " +
      count +
      " 组有理想参考　|　点击 Rank 查看详情，等待和路径余量为模型估计";
    const search = $("kgSearch"),
      order = $("kgOrder"),
      select = $("kgCall");
    search.value = state.query;
    if (!count && state.order === "gap") state.order = "spread";
    order.value = state.order;
    let visible = [];
    function empty() {
      viewDefault = null;
      if (!chat) {
        chosen = null;
        $("inspect").textContent = "暂无可对比的 Kernel 调用。";
      }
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
          gap: r.ideal != null ? r.max - r.ideal : -Infinity,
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
                (state.order === "gap" && r.ideal != null
                  ? delta(r.max - r.ideal)
                  : us(state.order === "spread" ? r.spread : r.max)) +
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
          add,
        );
      const { x, e } = item;
      const span = Math.max(r.max, r.ideal || 0, 0.001),
        n = graph.nodes[r.node];
      const members = new Set(n.incoming.map((k) => graph.edges[k].rank)).size;
      const ideal = r.ideal;
      const title = syncName(r),
        timing =
          ideal == null
            ? "Rank 极差 " + us(r.spread)
            : "理想 " + us(ideal) + " · 最慢偏差 " + delta(r.max - ideal);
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
      body.innerHTML = `<div class="row kgMeta"><b>${esc(title)} · ${r.items.length} / ${members} Rank</b><span class="ml">${singleLane && ideal == null ? "单个调用" : timing}</span></div>
      <div class="kgSelection"><h3 title="${esc(r.name)}">${esc(r.name)}</h3><div class="row kgActions"><button id="kgInvestigate">Kernel 性能归因 ↗</button><button id="kgPath">关键路径试算</button><button id="kgSource">源事件 ↗</button></div></div>
      <div class="kgRows"><div class="kgRow"><span>Rank</span><span>流 / 事件</span><span>${ideal != null ? "竖线为理想值 · μs" : "耗时 · μs"}</span><span>${ideal != null ? "偏差" : "比最快"}</span><span title="当前同流区间结束后到同步点最晚成员的模型时间差，并非该调用本身造成的等待">${n.op ? "同步等待" : "结束差"}</span></div>
      ${r.items
        .map(
          (
            i,
          ) => `<button class="kgRow" data-lane-id="${i.edge}" aria-pressed="${i === item}"><b>R${i.e.rank}</b><span>S${esc(i.e.stream)} / #${i.x[0]}</span>
      <span class="kgBar"><i style="width:${(100 * i.x[3]) / span}%"></i>${ideal != null ? '<em style="left:' + (100 * ideal) / span + '%"></em>' : ""}<b>${f(i.x[3])}</b></span>
      <span>${singleLane && ideal == null ? "—" : sign(i.x[3] - (ideal ?? r.min))}</span><span>${f(i.e.wait)}</span></button>`,
        )
        .join("")}</div>
      <p>${esc(note)} ${ideal == null && model.factor ? "当前调用缺少可比的 GEMM / Attention 参考。" : ""}</p>
      `;
      const rows = [
        ["运行", payload.target_run],
        ["同步位置", title],
        ["规则", sections[category(r)]],
        ["同区间同名序号", r.index],
        ["同流前置间隙", us(x[4])],
        [n.op ? "同步点预计等待" : "模型结束差", us(e.wait)],
        ["路径余量", us(e.slack)],
        ["Rank 极差", singleLane ? "—" : us(r.spread)],
      ];
      if (ideal != null)
        rows.push(
          ["校准运行", model.base],
          [
            "校准同名调用",
            "第 " +
              (item.order + 1) +
              " 次 · " +
              us(ideal / (state.fixed.has(r.signature) ? 1 : model.factor)),
          ],
          ["理想参考", us(ideal)],
          ["本次偏差", delta(x[3] - ideal)],
        );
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
      if (add) pick(rec);
      else if (!chat) inspect(rec);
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
          gapContext: {
            ideal,
            actual: x[3],
            spread: r.spread,
            rule: sections[category(r)],
            base: model.base,
            slack: e.slack,
          },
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
    module.exports = {
      catalog,
      calibrate,
      scaling,
      ringTime,
      collectives,
      summarize,
    };
  return { open, reset, restore, render };
})();
