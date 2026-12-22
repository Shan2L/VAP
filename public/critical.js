// The waterfall covers all retained steps. Only the selected representative step has a DAG.
const criticalView = (() => {
  let state;
  const reset = () => {
    state = {
      mode: 0,
      side: "b",
      key: null,
      node: null,
      edge: null,
      event: null,
      reduce: 50,
      scope: "one",
    };
  };
  const types = {
    gemm: "GEMM",
    attention: "Attention",
    other: "其他计算",
    memcpy: "内存复制",
    overlap: "重叠",
    comm_xfer: "通信传输",
    comm_wait: "通信等待",
    comm_unmatched: "未匹配通信",
    pp_xfer: "流水线传输",
    bubble: "流水线气泡",
    idle: "空闲",
    residual: "未分配 / 舍入",
  };
  const unavailable = {
    cycle: "通信顺序形成环，无法建立可靠路径",
    limit: "此步事件过多，已跳过建图",
    overlap: "同一流上存在重叠，无法确定串行顺序",
    no_stream: "没有带流编号的完整事件",
  };
  const us = (x) => f(x, 2) + " μs",
    diff = (x) => sign(x, 2) + " μs";
  const name = (n) =>
    n.ordinal
      ? (n.role ? n.role.toUpperCase() + " · " : "") + n.op + " #" + n.ordinal
      : "GPU 结束";
  const graph = () => D.timeline?.[state.side]?.critical;
  const highlight = (d) => (d > 0 ? "#ffb172" : "#70e5cd");
  function focus(r, cite = false) {
    viewDefault = r;
    if (cite) pick(r);
    else if (!chat) inspect(r);
  }
  const snapshot = () => ({ pathState: { ...state } });
  function breakdown() {
    const rows =
      D.waterfall?.items ||
      Object.keys(D.round.a).map((key) => ({
        key,
        a: D.round.a[key],
        b: D.round.b[key],
        delta: D.round.b[key] - D.round.a[key],
      }));
    const delta = D.waterfall?.delta ?? D.round_us.b - D.round_us.a;
    const residual =
      D.waterfall?.residual ?? delta - rows.reduce((v, r) => v + r.delta, 0);
    const items = rows
      .filter((r) => Math.abs(r.delta) >= 0.001)
      .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
    if (Math.abs(residual) >= 0.0005 || !items.length)
      items.push({ key: "residual", delta: residual });
    return { items, delta };
  }
  function waterfall(cite) {
    const { items, delta } = breakdown();
    let total = 0;
    const levels = items.map((x) => {
      const old = total;
      total += x.delta;
      return [old, total];
    });
    const hi = Math.max(0, ...levels.flat()),
      lo = Math.min(0, ...levels.flat()),
      at = (v) => ((v - lo) / (hi - lo || 1)) * 100;
    const selected = items.find((x) => x.key === state.key) || items[0];
    state.key = selected.key;
    const isComm = selected.key.startsWith("comm_");
    const metric =
      selected.key === "comm_wait"
        ? "wait_us"
        : selected.key === "comm_xfer"
          ? "xfer_us"
          : "duration_us";
    const comms = (D.collectives || [])
      .filter((x) => x.dim !== "pp")
      .map((x) => {
        const cost = (s) => (x[s]?.count || 0) * (x[s]?.[metric] || 0);
        return {
          ...x,
          left: cost("a"),
          right: cost("b"),
          delta: cost("b") - cost("a"),
        };
      })
      .sort((x, y) => Math.abs(y.delta) - Math.abs(x.delta));
    const unit = $("phase").value === "decode" ? "每 token" : "每轮";
    const explain =
      (D.sequences_per_step?.a !== D.sequences_per_step?.b
        ? "两组活跃序列数不同。"
        : "") +
      "B − A · " +
      unit +
      "每卡平均。等待按组内最短通信耗时估算。分类可相加，单项的变化不证明根因。";
    const target = $("cpBody");
    target.innerHTML = `
<div class="cpSummary"><div><small>全样本 · GPU 平均耗时变化</small><strong style="color:${highlight(delta)}">${diff(delta)}</strong></div><div><small>A　${D.steps.a} 步</small><b>${ms(D.round_us.a)}</b></div><div><small>B　${D.steps.b} 步</small><b>${ms(D.round_us.b)}</b></div><div><small>差值标准误</small><b>${D.round_delta_se_us == null ? "—" : us(D.round_delta_se_us)}</b></div></div>
<div class="cpChart" style="--zero:${at(0)}%">${items
      .map(({ key, delta }, i) => {
        const [l, r] = levels[i].map(at);
        return `<button data-bar="${i}" aria-pressed="${key === selected.key}" title="累计 ${diff(levels[i][1])}" style="--tone:${highlight(delta)}"><span>${esc(types[key] || key)}</span><i><em style="left:${Math.min(l, r)}%;width:${Math.abs(r - l)}%"></em><u style="left:${r}%"></u></i><b>${sign(delta, Math.abs(delta) < 0.01 ? 3 : 2)}</b></button>`;
      })
      .join("")}</div>
<p class="cpHint">${explain} 单位 μs。</p>
${
  isComm && comms.length && selected.key !== "comm_unmatched"
    ? `<div class="cpSub">按通信角色拆看 · ${types[selected.key]} <small>近似原始时长，含重叠</small></div>
${comms
  .slice(0, 8)
  .map(
    (x, i) =>
      `<button class="cpRole" data-role="${i}"><b>${esc(x.role.toUpperCase())}</b><span>${esc(x.dim + " · " + x.op)}</span><span>${f(x.left, 1)} → ${f(x.right, 1)}</span><strong style="color:${highlight(x.delta)}">${diff(x.delta)}</strong><span>↗</span></button>`,
  )
  .join("")}`
    : `<button id="cpExplore">查看代表步依赖 →</button>`
}
`;
    target.querySelectorAll("[data-bar]").forEach(
      (el) =>
        (el.onclick = () => {
          state.key = items[+el.dataset.bar].key;
          waterfall(true);
          $("cpBody")
            .querySelector("[aria-pressed=true]")
            ?.focus({ preventScroll: true });
        }),
    );
    target.querySelectorAll("[data-role]").forEach(
      (el) =>
        (el.onclick = () => {
          const row = comms[+el.dataset.role];
          const ev = record(
            row.role.toUpperCase() + " · " + row.op,
            "原始通信时长分解",
            [
              ["类别", types[selected.key]],
              ["A → B", us(row.left) + " → " + us(row.right)],
              ["变化", diff(row.delta)],
            ],
            "按频次乘以平均时长估算，可能与计算重叠。",
            snapshot(),
          );
          if (chat) {
            pick(ev);
            return;
          }
          const g = graph();
          const ids = g?.nodes
            ?.map((n, i) => ({ n, i }))
            .filter(
              ({ n }) =>
                row.dim === "tp" && n.role === row.role && n.op === row.op,
            );
          if (!ids?.length) {
            inspect({
              ...ev,
              body:
                ev.body +
                " 当前代表步没有该角色的可用路径，可在通信对照页检查组内时长及前序事件。",
              jump: 5,
            });
            return;
          }
          state.node = ids.sort((x, y) => spread(g, y.n) - spread(g, x.n))[0].i;
          state.edge = null;
          state.mode = 1;
          render();
        }),
    );
    if ($("cpExplore"))
      $("cpExplore").onclick = () => {
        state.mode = 1;
        render();
      };
    if (selected.key !== "residual") {
      const ranks = ["a", "b"].flatMap((side) =>
        (D.ranks?.[side] || []).map((r) => ({
          side,
          rank: r.rank,
          amount: r.values[selected.key] || 0,
        })),
      );
      const high = Math.max(0.001, ...ranks.map((x) => x.amount));
      const div = document.createElement("div");
      div.innerHTML =
        '<div class="cpSub">各 Rank · ' +
        esc(types[selected.key] || selected.key) +
        "<small>每卡均值 · 点击查看证据</small></div>" +
        ["a", "b"]
          .map(
            (side) =>
              '<div class="cpRanks"><b>' +
              esc(tp(side)) +
              "</b><div>" +
              ranks
                .map((x, i) =>
                  x.side === side
                    ? '<button data-evidence="' +
                      i +
                      '" style="--v:' +
                      (x.amount / high) * 100 +
                      '%">R' +
                      x.rank +
                      "　" +
                      us(x.amount) +
                      "</button>"
                    : "",
                )
                .join("") +
              "</div></div>",
          )
          .join("");
      div.querySelectorAll("[data-evidence]").forEach(
        (btn) =>
          (btn.onclick = () => {
            const x = ranks[+btn.dataset.evidence];
            pick(
              record(
                tp(x.side) + " · R" + x.rank,
                types[selected.key] || selected.key,
                [
                  ["耗时", us(x.amount)],
                  ["口径", unit + " · " + D.steps[x.side] + " 步"],
                  ["全组 B − A", diff(selected.delta)],
                ],
                explain,
                { ...snapshot(), s: x.side, rank: x.rank, jump: 1 },
              ),
            );
          }),
      );
      const raw = (D.kernels || [])
        .filter((k) => k.kind === selected.key)
        .sort((x, y) => Math.abs(y.b_us - y.a_us) - Math.abs(x.b_us - x.a_us))
        .slice(0, 5);
      if (raw.length) {
        const list = document.createElement("div");
        list.innerHTML =
          '<div class="cpSub">相关 Kernel · 原始时长变化<small>含重叠，最多展示五项</small></div>' +
          raw
            .map(
              (x, i) =>
                '<button data-raw="' +
                i +
                '" class="cpRaw"><span>' +
                esc(x.name) +
                '</span><b style="color:' +
                highlight(x.b_us - x.a_us) +
                '">' +
                diff(x.b_us - x.a_us) +
                "</b></button>",
            )
            .join("");
        list.querySelectorAll("[data-raw]").forEach(
          (btn) =>
            (btn.onclick = () => {
              const x = raw[+btn.dataset.raw];
              const ev = record(
                x.name,
                "原始 Kernel 时长",
                [
                  ["A", us(x.a_us)],
                  ["B", us(x.b_us)],
                  ["B − A", diff(x.b_us - x.a_us)],
                ],
                "原始时间包含重叠。名称相同不能保证工作量相同。",
                { ...snapshot(), jump: 4 },
              );
              pick(ev);
            }),
        );
        div.prepend(list);
      }
      target.append(div);
    }

    const facts = [
      ["B − A", diff(selected.delta)],
      ["合计", diff(delta)],
      ["口径", unit + " · " + D.steps.a + " / " + D.steps.b + " 步"],
    ];
    if (selected.key !== "residual")
      facts.unshift(["基线 A", us(selected.a)], ["目标 B", us(selected.b)]);
    if (isComm && selected.key !== "comm_unmatched" && comms.length)
      facts.push([
        "最大原始分项",
        comms[0].role + " · " + diff(comms[0].delta),
      ]);
    focus(
      record(
        types[selected.key] || selected.key,
        "回退分解 · " + $("phase").value,
        facts,
        explain,
        {
          ...snapshot(),
          value: diff(selected.delta),
          tint: highlight(selected.delta),
        },
      ),
      cite,
    );
  }
  const spread = (g, n) =>
    Math.max(0, ...n.incoming.map((i) => g.edges[i].wait));
  function selectNode(g, i) {
    state.node = i;
    state.edge = null;
    state.event = null;
  }
  // Compute the counterfactual on the entire DAG, not just the selected rank.
  function replay(g, selected, event, fraction, scope) {
    const finish = [],
      arrival = [],
      cuts = [],
      target = g.edges[selected];
    let calls = 0;
    for (const j of g.order) {
      const n = g.nodes[j];
      let start = 0;
      for (const k of n.incoming) {
        const e = g.edges[k];
        let cut = 0;
        if (scope === "one") {
          if (k === selected) {
            cut = event[3] * fraction;
            calls++;
          }
        } else if (scope === "all" || target.rank === e.rank) {
          for (const x of e.events)
            if (x[1] === event[1] && x[2] === event[2]) {
              cut += x[3] * fraction;
              calls++;
            }
        }
        cuts[k] = cut;
        arrival[k] = finish[e.src] + Math.max(0, e.cost - cut);
        start = Math.max(start, arrival[k]);
      }
      finish[j] = start + n.transfer;
    }
    return { finish, arrival, cuts, calls };
  }

  function locate(side, rank, eventID) {
    const g = D.timeline?.[side]?.critical;
    if (!g?.edges || eventID == null) return;
    for (let i = 0; i < g.edges.length; i++) {
      const e = g.edges[i];
      if (e.rank !== rank) continue;
      const slot = e.events.findIndex((x) => x[0] === eventID);
      if (slot >= 0 || e.comm === eventID)
        return { node: e.dst, edge: i, event: slot >= 0 ? slot : null };
    }
  }
  function open(side, position) {
    Object.assign(state, position, { mode: 1, side, scope: "one" });
    openTab(7);
  }

  // Compare the same occurrence when two streams have equal numbers of matches.
  // Never use a displayed (possibly clipped) name to merge distinct kernels.
  function correspondingSlot(from, origin, slot, to, target) {
    const ev = origin?.events[slot];
    if (!ev || !target) return null;
    const key = from.names[ev[1]];
    if (from !== to && key.length >= 512) return null;
    const id = from === to ? ev[1] : to.names.indexOf(key);
    const hits = (e, idx) =>
      e.events.flatMap((x, i) => (x[1] === idx && x[2] === ev[2] ? [i] : []));
    const left = hits(origin, ev[1]),
      right = hits(target, id);
    return left.length === right.length ? right[left.indexOf(slot)] : null;
  }
  function counterpart(current, next) {
    const left = graph(),
      right = D.timeline?.[next]?.critical;
    if (
      !left?.nodes[current] ||
      !right?.nodes ||
      current === left.nodes.length - 1
    )
      return {};
    const ref = left.nodes[current];
    const ranks = (g, n) =>
      n.incoming
        .map((i) => g.edges[i].rank)
        .sort((a, b) => a - b)
        .join(",");
    const matches = right.nodes
      .map((n, i) => ({ n, i }))
      .filter(
        ({ n }) =>
          n.op === ref.op &&
          n.ordinal === ref.ordinal &&
          n.role === ref.role &&
          ranks(right, n) === ranks(left, ref),
      );
    if (matches.length !== 1) return {};
    const { n, i } = matches[0],
      rank = left.edges[state.edge]?.rank;
    const edge = n.incoming.find((idx) => right.edges[idx].rank === rank);
    return {
      node: i,
      edge,
      event: correspondingSlot(
        left,
        left.edges[state.edge],
        state.event,
        right,
        right.edges[edge],
      ),
    };
  }
  function strip(g, e) {
    if (!e.events.length || !e.cost) return "";
    return (
      '<div class="cpStrip" aria-label="同流事件，宽度按耗时显示">' +
      e.events
        .map((x, i) => {
          const gap = (x[4] * 100) / e.cost;
          return (
            '<button tabindex="-1" data-slot="' +
            i +
            '" aria-label="事件 ' +
            x[0] +
            '" aria-pressed="' +
            (state.event === i) +
            '" title="#' +
            x[0] +
            " · " +
            esc(g.names[x[1]]) +
            " · " +
            us(x[3]) +
            '" style="--tone:' +
            (colors[x[2]] || "#97aac2") +
            ";margin-left:" +
            gap +
            "%;width:" +
            (100 * x[3]) / e.cost +
            '%"></button>'
          );
        })
        .join("") +
      "</div>"
    );
  }
  function propagation(g, j, trial) {
    // Only mark downstream nodes reachable from this selection.
    const touched = new Set([j]),
      result = [];
    for (const i of g.order) {
      const node = g.nodes[i];
      if (
        !touched.has(i) &&
        !node.incoming.some((k) => touched.has(g.edges[k].src))
      )
        continue;
      touched.add(i);
      const gain = Math.max(0, node.finish - trial.finish[i]);
      const active = node.incoming.filter(
        (k) =>
          Math.abs(trial.arrival[k] + node.transfer - trial.finish[i]) < 1e-5,
      );
      const ranks = Array.from(new Set(active.map((k) => g.edges[k].rank)));
      result.push({
        i,
        gain,
        ranks,
        active,
        changed: active.some((k) => g.edges[k].wait > 0),
      });
    }
    return result;
  }

  function path(cite = false) {
    const g = graph(),
      side = state.side,
      body = $("cpBody"),
      t = D.timeline?.[side];
    if (!g?.nodes) {
      body.innerHTML =
        '<div class="cpEmpty"><h2>' +
        esc(unavailable[g?.unavailable] || "这份报告没有事件依赖图") +
        '</h2><p>可保留全样本分解，或用原始 Trace 重新解析。</p><button id="cpFallback">查看已记录的通信对照 →</button></div>';
      $("cpFallback").onclick = () => {
        peerSide = side;
        peerIdx = 0;
        openTab(5);
      };
      viewDefault = null;
      if (!chat) {
        chosen = null;
        $("inspect").textContent = "当前报告无法计算事件余量或模拟加速。";
      }
      return;
    }
    const { nodes, edges, summary: m } = g;
    const ids = g.order
      .filter((i) => i !== 0)
      .sort((x, y) => nodes[x].finish - nodes[y].finish);
    if (!nodes[state.node])
      selectNode(
        g,
        ids
          .filter((i) => i !== nodes.length - 1 && nodes[i].slack === 0)
          .sort((x, y) => spread(g, nodes[y]) - spread(g, nodes[x]))[0] ??
          ids.at(-1),
      );
    const j = state.node,
      n = nodes[j],
      isEnd = j === nodes.length - 1;
    if (!n.incoming.includes(state.edge)) {
      state.edge = n.incoming.reduce((a, b) =>
        edges[a].arrival >= edges[b].arrival ? a : b,
      );
      state.event = null;
    }
    const e = edges[state.edge];
    const selectable = e.events
      .map((x, i) => ({ x, i }))
      .filter(({ x }) => x[2] !== "comm");
    if (!e.events[state.event])
      state.event = selectable.sort((a, b) => b.x[3] - a.x[3])[0]?.i ?? null;
    const ev = e.events[state.event],
      kernel = ev ? g.names[ev[1]] : "";
    const compute = ev && ev[2] !== "comm";
    const incoming = n.incoming.map((i) => edges[i]),
      base = Math.min(...incoming.map((x) => nodes[x.src].finish)),
      end = n.finish - n.transfer,
      range = end - base || 1;
    const slow = incoming
      .filter((x) => x.wait === 0)
      .map((x) => "R" + x.rank)
      .join("/");
    const title = isEnd ? "最后一条流结束" : name(n);
    const maxWait = ids.reduce(
      (v, i) => Math.max(v, i === nodes.length - 1 ? 0 : spread(g, nodes[i])),
      0,
    );
    const worst = ids.reduce((a, b) =>
      (nodes[a].wait_difference_us || 0) >= (nodes[b].wait_difference_us || 0)
        ? a
        : b,
    );
    const disagree = (nodes[worst].wait_difference_us || 0) > 5;
    const notes =
      (payload.single
        ? "共用切片起点，保留首事件偏移。"
        : "各 Rank 步起点对齐。") +
      "同流顺序来自 Trace，固定间隙。TP 同步按最晚到达加最短传输建模。其它流独立，未含 CPU 和步尾空闲。";
    body.innerHTML = `
<div class="cpPathHead"><b>代表步 ${t.sample_index + 1} / ${t.median_of}</b><span>模型 ${us(m.model_us)}　记录的末事件 ${us(m.observed_gpu_us)} · 差 ${diff(m.model_us - m.observed_gpu_us)}</span>${disagree ? '<button id="cpLoss" title="定位模型等待与组内时长差分歧最大的位置">#' + nodes[worst].ordinal + " 等待偏差 " + us(nodes[worst].wait_difference_us) + " ↗</button>" : ""}</div>
<div class="cpMap" aria-label="各同步点的最大等待，亮色显示关键路径">${ids.map((i) => `<button class="${i === nodes.length - 1 ? "cpSink" : ""}" data-sync="${i}" aria-label="${esc(name(nodes[i]))}" title="${esc(name(nodes[i]))} · ${i === nodes.length - 1 ? "最大结束差" : "最长等待"} ${us(spread(g, nodes[i]))}" aria-pressed="${i === j}" style="--h:${i === nodes.length - 1 ? 50 : 12 + (84 * spread(g, nodes[i])) / (maxWait || 1)}%;--tone:${nodes[i].slack === 0 ? "#69e0ca" : "#63779c"}"></button>`).join("")}</div>
<div class="cpNav"><button id="cpPrev" ${j === ids[0] ? "disabled" : ""}>‹ 上一处</button><select id="cpNode" aria-label="同步位置">${ids.map((i) => `<option value="${i}" ${i === j ? "selected" : ""}>${esc(name(nodes[i]))} · ${nodes[i].slack === 0 ? "关键" : "可延迟 " + us(nodes[i].slack)} · R${edges[nodes[i].incoming[0]].rank} 组</option>`).join("")}</select><button id="cpNext" ${j === ids.at(-1) ? "disabled" : ""}>下一处 ›</button></div>
<div class="cpSub">${isEnd ? "最后结束" : "最晚到达"}　${esc(slow)} <small>■ 同流区间　<span>▨ ${isEnd ? "结束差" : "等待"}</span>　${isEnd ? "" : "传输 " + us(n.transfer) + (n.inferred ? " · 推断组" : " · 已记录组")}</small></div>
<div class="cpLaneLabel"><span>Rank / 流</span><span>原始模型 · 白线为试算到达点</span><span>原模型</span><span>试算后</span></div>
<div class="cpLanes">${n.incoming
      .map((i) => {
        const x = edges[i];
        return `<button data-edge="${i}" aria-pressed="${i === state.edge}" title="到达 ${us(x.arrival)} · 余量 ${us(x.slack)}"><span>R${x.rank} · S${esc(x.stream)}</span><i><em style="left:${Math.max(0, ((nodes[x.src].finish - base) / range) * 100)}%;width:${(x.cost / range) * 100}%;--tone:${x.slack === 0 ? "#68e2c9" : "#82a8f7"}"></em><u style="width:${(x.wait / range) * 100}%"></u><s></s></i><b>${us(x.wait)}</b><strong>—</strong></button>`;
      })
      .join("")}</div>
${strip(g, e)}<div class="cpNav"><b>R${e.rank}</b><select id="cpEvent" aria-label="选择同流事件" ${e.events.length ? "" : "disabled"}>${e.events.map((x, i) => `<option value="${i}" ${state.event === i ? "selected" : ""}>#${x[0]}　${us(x[3])}　${esc(g.names[x[1]])}</option>`).join("") || "<option>该段没有独立事件</option>"}</select><button id="cpSource" ${ev ? "" : "disabled"}>源事件 ↗</button>${isEnd ? "" : '<button id="cpComm">通信 ↗</button>'}</div>
<div class="cpSim"><div><b>${e.slack === 0 ? "关键段" : "非关键段"}</b>　延迟余量 ${us(e.slack)}　<small>该段可推迟多久而不改变模型终点</small></div>
${compute ? `<label><select id="cpScope" aria-label="模拟范围"><option value="one">单次调用</option><option value="rank">本 Rank 同名</option><option value="all">全部 Rank 同名</option></select>耗时缩短 <input id="cpCut" type="range" min="0" max="100" step="5" value="${state.reduce}"><b id="cpPct"></b></label><output id="cpResult"></output><div id="cpPropagation"></div><div id="cpFlow" title="点击同步点后将以新位置重新试算"></div>` : "请选取计算或复制事件进行模拟。"}</div>
<details class="cpHint"><summary>模型假设与覆盖 · ${m.events} 个事件 · ${m.inferred}/${m.joins} 个通信组由拓扑推断</summary>${notes} 同名范围按完整 Kernel 名称和类别匹配，可能包含不同工作量。试算仅覆盖代表步，点击传播链会改用新位置重新试算。${m.max_wait_difference_us != null ? "模型等待与组内时长差的最大偏差 " + us(m.max_wait_difference_us) + "。" : ""} 已跳过 ${m.skipped} 个不完整事件，${m.fixed_comm} 个其它通信按原时长保留。上方短柱高度表示各同步点最长等待，绿色标出关键路径。余量为零时仍可能有多条等长路径。</details>`;

    function update(attach = false) {
      const rows = [
        ["同步位置", title],
        ["最晚成员", slow],
        ["到达", us(e.arrival)],
        ["延迟余量", us(e.slack)],
        [isEnd ? "结束差" : "模型等待", us(e.wait)],
      ];
      if (!isEnd)
        rows.push(
          ["通信原始耗时", us(e.duration)],
          [
            "组内最大等待偏差",
            us(
              n.wait_difference_us ??
                Math.max(
                  ...incoming.map((x) =>
                    Math.abs(x.wait - (x.duration - n.transfer)),
                  ),
                ),
            ),
          ],
          ["通信估计等待", us(e.duration - n.transfer)],
        );
      if (ev)
        rows.push(
          ["源事件", "#" + ev[0] + " · " + us(ev[3])],
          ["前序间隙", us(ev[4])],
        );
      if (compute) {
        const trial = replay(
          g,
          state.edge,
          ev,
          state.reduce / 100,
          state.scope,
        );
        const flow = propagation(g, j, trial);
        const local = flow[0],
          wall = flow.at(-1).gain;
        const endAt = trial.finish[j] - n.transfer;
        const leaders = local.ranks.map((x) => "R" + x).join("/");
        const out =
          (state.scope === "one"
            ? "单次节省 " + us(trial.cuts[state.edge])
            : "调整 " + trial.calls + " 次调用") +
          (isEnd ? "" : "　→　同步提前 " + us(local.gain)) +
          "　→　模型终点提前 " +
          us(wall);
        $("cpPct").textContent = state.reduce + "%";
        $("cpResult").textContent = out;
        for (const button of body.querySelectorAll("[data-edge]")) {
          const idx = +button.dataset.edge;
          const x = edges[idx],
            wait = Math.max(0, endAt - trial.arrival[idx]);
          button.querySelector("strong").textContent = us(wait);
          button.title =
            "到达 " +
            us(x.arrival) +
            " · 余量 " +
            us(x.slack) +
            " · 试算后等待 " +
            us(wait);
          button.querySelector("s").style.left =
            Math.max(
              0,
              Math.min(100, (100 * (trial.arrival[idx] - base)) / range),
            ) + "%";
        }
        const lost = flow.find((x) => x.gain + 0.001 < local.gain);
        const changes = flow.filter((x) => x.changed);
        const caption =
          "试算后最晚 " +
          leaders +
          (local.changed ? " · 限制成员发生变化" : "") +
          (lost ? " · 从 " + name(nodes[lost.i]) + " 开始部分收益被抵消" : "");
        $("cpPropagation").textContent = caption;
        const steps = flow.filter(
          (v, i) =>
            i < 3 || v === lost || v === changes[0] || i === flow.length - 1,
        );
        $("cpFlow").innerHTML = steps
          .map(
            ({ i, gain, ranks, changed }) =>
              '<button data-follow="' +
              i +
              '" title="' +
              esc(name(nodes[i])) +
              " · 试算后最晚 R" +
              ranks.join("/R") +
              '" class="' +
              (changed ? "cpChange" : "") +
              '">' +
              (nodes[i].ordinal ? "#" + nodes[i].ordinal : "终点") +
              "　" +
              us(gain) +
              "</button>",
          )
          .join("<span>→</span>");
        rows.push(
          [
            "试算范围",
            { one: "单次调用", rank: "当前 Rank 同名", all: "所有 Rank 同名" }[
              state.scope
            ],
          ],
          ["模拟缩短 " + state.reduce + "%", out],
          ["等待变化", caption],
        );
      }
      rows.push(["模型终点偏差", diff(m.model_us - m.observed_gpu_us)]);
      const r = record(
        kernel || title,
        tp(side) + " · R" + e.rank + " · 代表步 " + (t.sample_index + 1),
        rows,
        notes,
        { ...snapshot(), s: side, rank: e.rank, eventID: ev?.[0] ?? e.comm },
      );
      focus(r, attach);
      return r;
    }
    let current = update(cite);
    function move(i) {
      selectNode(g, +i);
      path(true);
    }
    body
      .querySelectorAll("[data-sync]")
      .forEach((b) => (b.onclick = () => move(b.dataset.sync)));
    if ($("cpLoss")) $("cpLoss").onclick = () => move(worst);
    $("cpPrev").onclick = () => move(ids[ids.indexOf(j) - 1]);
    $("cpNext").onclick = () => move(ids[ids.indexOf(j) + 1]);
    $("cpNode").onchange = (e) => move(e.target.value);
    body.querySelectorAll("[data-edge]").forEach(
      (b) =>
        (b.onclick = () => {
          const next = +b.dataset.edge;
          state.event = correspondingSlot(g, e, state.event, g, edges[next]);
          state.edge = next;
          path(true);
        }),
    );
    $("cpEvent").onchange = (el) => {
      state.event = +el.target.value;
      path(true);
      $("cpEvent").focus({ preventScroll: true });
    };
    $("cpSource").onclick = () => eventBrowser.open(current);
    if (compute && side === "b") {
      const btn = document.createElement("button");
      btn.textContent = "跨 Rank 对比";
      btn.onclick = () => kernelGap.open(state.edge, state.event);
      $("cpSource").before(btn);
    }
    if ($("cpComm"))
      $("cpComm").onclick = () =>
        eventBrowser.open({ ...current, eventID: e.comm });
    body.querySelectorAll("[data-slot]").forEach(
      (btn) =>
        (btn.onclick = () => {
          state.event = +btn.dataset.slot;
          path(true);
        }),
    );
    const map = body.querySelector(".cpMap");
    const active = map.querySelector("[aria-pressed=true]");
    if (active) map.scrollLeft = active.offsetLeft - map.clientWidth / 2;
    if ($("cpCut")) {
      $("cpFlow").onclick = (el) => {
        const b = el.target.closest("[data-follow]");
        if (b) move(b.dataset.follow);
      };
      $("cpScope").value = state.scope;
      $("cpScope").onchange = (el) => {
        state.scope = el.target.value;
        current = update(true);
      };
      $("cpCut").oninput = (el) => {
        state.reduce = +el.target.value;
        current = update();
      };
      $("cpCut").onchange = () => {
        if (chat) addRef(current);
      };
    }
  }
  function render() {
    if (payload.single) state.mode = 1;
    const box = $("canvas");
    box.innerHTML =
      '<div class="cp"><div class="cpNav">' +
      (payload.single
        ? ""
        : pill(["回退分解", "依赖与试算"], state.mode, "cpMode")) +
      (state.mode && !payload.single
        ? pill([tp("a"), tp("b")], state.side === "a" ? 0 : 1, "cpSide")
        : "") +
      '</div><div id="cpBody"></div></div>';
    if (!payload.single)
      handlePill("cpMode", (i) => {
        state.mode = i;
        render();
      });
    if (state.mode && !payload.single)
      handlePill("cpSide", (i) => {
        const next = i ? "b" : "a";
        if (next !== state.side) {
          const other = counterpart(state.node, next);
          Object.assign(
            state,
            { node: null, edge: null, event: null, side: next },
            other,
          );
        }
        render();
      });
    $("status").textContent = state.mode
      ? "代表步模型 · 选择同步点 → Rank → 同流事件 · 白线显示试算到达时刻 · 点击传播链重新选点"
      : "按 B − A 分解 · 橙色增加，绿色减少 · 点击条形查看细分";
    if (state.mode) path();
    else waterfall(false);
  }
  if (typeof module !== "undefined" && module.exports)
    module.exports = { replay, propagation, correspondingSlot };
  return {
    render,
    locate,
    open,
    reset,
    restore: (s) => {
      state = { ...s };
    },
  };
})();
