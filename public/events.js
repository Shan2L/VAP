// Event IDs are ordinal positions in one versioned rank trace, not correlation IDs.
const eventBrowser = (() => {
  let state = null,
    serial = 0,
    back = [],
    returnTo = null;
  const tracks = () =>
    ["a", "b"].flatMap((side) =>
      (D.timeline[side]?.ranks || []).map((t) => ({ ...t, side })),
    );
  const origin = (t) => t.origin_us;
  function reset() {
    serial++;
    state = null;
    back = [];
    returnTo = null;
  }
  function open(r) {
    reset();
    returnTo = r;
    if (r.range) {
      const [x, y, lo, hi] = r.range;
      state = { index: lo, window: [x, y], selected: [lo, hi] };
    } else {
      const index = tracks().findIndex(
        (t) => t.side === r.s && t.rank === r.rank,
      );
      if (index < 0) return;
      state = { index, event_id: r.eventID, window: r.eventWindow };
    }
    openTab(6);
  }
  const cpuLabels = {
    external_id: "External ID 匹配",
    contained: "同线程时间包含",
    missing: "未记录 CPU 上下文",
    missing_thread: "线程信息不全",
    ambiguous_external: "External ID 不唯一",
    ambiguous_containment: "同级时间区间不唯一",
  };
  function brief(e) {
    return e ? "#" + e.event_id + " · " + e.name : "—";
  }
  function describe(d, t, link) {
    const { gpu: g, launch: l, cpu: c } = d;
    const ts = g.ts - origin(t);
    const rows = [
      ["文件内事件 ID", g.event_id],
      ["Stream", g.stream ?? "—"],
      ["Correlation", g.corr ?? "—"],
      [
        payload.source_only ? "相对首个 GPU 事件" : "相对代表步起点",
        f(ts, 3) + " μs",
      ],
      ["文件时间戳", String(g.ts) + " μs"],
      [c?.kind === "user_annotation" ? "CPU 标记" : "CPU 算子", brief(c)],
      ["CPU 依据", cpuLabels[d.cpu_match]],
      ["Launch", brief(l)],
      ["共享启动的 GPU 事件", d.fanout ?? "—"],
      ["GPU", g.name],
    ];
    if (l)
      rows.push(
        ["CPU 线程", l.pid + " / " + l.tid],
        ["Launch 耗时", f(l.dur, 3) + " μs"],
      );
    if (link)
      rows.push(
        [
          link.pre ? "后续通信" : "通信",
          link.dim + " · " + link.op + " #" + link.ordinal,
        ],
        ["参与 Rank", link.events.map((x) => x[0]).join(", ")],
        ["通信组", link.inferred ? "拓扑推断" : "已记录"],
      );
    if (link) {
      const durations = link.events.map((e) => e[2]);
      rows.push([
        link.pre ? "前驱时长差" : "组内时长差",
        f(Math.max(...durations) - Math.min(...durations), 3) + " μs",
      ]);
    }
    const within = ts < D.timeline[t.side].window_us && ts + g.dur > 0;
    return record(
      "R" + t.rank + " / S" + (g.stream ?? "—") + " · #" + g.event_id,
      payload.comparison[t.side].run +
        " · " +
        (payload.source_only
          ? "完整切片"
          : within
            ? "代表步"
            : "代表步外 · 全文件"),
      rows,
      "同流顺序与同一次启动可用于追踪上下文。时间包含无法证明调用关系，多次启动复用同一 ID 时不自动选择。",
      {
        value: f(g.dur, 3) + " μs",
        s: t.side,
        rank: t.rank,
        eventID: g.event_id,
        eventState: { ...state, event_id: g.event_id },
        ...(within &&
        (payload.single || D.timeline.a) &&
        D.timeline.b &&
        t.spans?.length
          ? { jump: 1, eventWindow: [ts, ts + g.dur] }
          : {}),
      },
    );
  }
  function go(next, cite = false) {
    if (state) {
      state.scroll = $("eventList")?.scrollTop;
      if (
        next.offset != null &&
        next.offset === state.offset &&
        next.event_id != null
      )
        next.scroll = state.scroll;
      back.push({ ...state });
      if (back.length > 48) back.shift();
    }
    state = next;
    render(cite);
  }
  function previous() {
    if (back.length) {
      state = back.pop();
      render();
      return;
    }
    if (returnTo) {
      const r = returnTo;
      returnTo = null;
      if (r.diagnostic) signals.resume(r);
      else if (chat) openTab(r.tab);
      else restore(r);
    }
  }
  function drawDetail(d, t) {
    const { gpu: g, launch: l, cpu: c } = d;
    const diagnostic = returnTo?.diagnostic;
    const context = diagnostic?.side === t.side ? diagnostic.row.details : null;
    const matched = context?.events?.some(
      ([rank, id]) => rank === t.rank && id === g.event_id,
    );
    const isPredecessor = context?.predecessors?.some(
      ([rank, id]) => rank === t.rank && id === g.event_id,
    );
    const link = isPredecessor
      ? { ...context, events: context.predecessors, pre: true }
      : matched
        ? context
        : D.timeline[t.side].links?.find((p) =>
            p.events.some(([rank, id]) => rank === t.rank && id === g.event_id),
          );
    const item = describe(d, t, link);
    viewDefault = item;
    const nav = $("eventDetail");
    nav.innerHTML =
      '<button id="prior">← 上一个</button><span>同流事件 · S' +
      esc(g.stream ?? "—") +
      '</span><button id="following">下一个 →</button>';
    for (const [id, neighbor] of [
      ["prior", d.previous],
      ["following", d.next],
    ]) {
      const btn = $(id);
      btn.disabled = !neighbor;
      if (neighbor) {
        btn.title = brief(neighbor);
        btn.onclick = () =>
          go({ index: state.index, event_id: neighbor.event_id }, true);
      }
    }
    if (chat) return item;
    inspect(item);
    const panel = $("inspect");
    const fields = document.createElement("details");
    fields.className = "rawEvent";
    fields.innerHTML = "<summary>完整字段与匹配依据</summary>";
    fields.append(panel.querySelector("dl"), panel.querySelector("p"));
    const actions = document.createElement("div");
    actions.className = "eventActions";
    const jump = $("jump");
    if (jump) {
      jump.textContent = "定位时间轴";
      actions.append(jump);
    }
    const position = criticalView.locate(t.side, t.rank, g.event_id);
    if (position) {
      const btn = document.createElement("button");
      btn.id = "sourcePath";
      btn.textContent = "关键路径 ↗";
      btn.title = "定位到当前事件所在的同流区间";
      btn.onclick = () => criticalView.open(t.side, position);
      actions.append(btn);
      if (
        t.side === "b" &&
        (position.event == null ||
          D.timeline.b.critical.edges[position.edge].events[
            position.event
          ][2] !== "comm")
      ) {
        const peers = document.createElement("button");
        peers.textContent =
          position.event == null ? "通信偏差" : "跨 Rank 对比";
        peers.onclick = () => kernelGap.open(position.edge, position.event);
        actions.append(peers);
      }
    }
    const attach = $("attach");
    attach.textContent = "＋ 引用";
    attach.title = "把当前事件添加到对话";
    actions.append(attach);
    const element = document.createElement("div");
    element.className = "eventInspector";
    const node = (
      label,
      name,
      note,
    ) => `<div class="eventStep"><small>${esc(label)}</small>
        <strong title="${esc(name)}">${esc(name)}</strong><span>${esc(note)}</span></div>`;
    element.innerHTML = `<div class="eventHeading">
       <span>Rank ${t.rank}　/　Stream ${esc(g.stream ?? "—")}　/　#${g.event_id}</span>
       <h2 title="${esc(g.name)}">${esc(g.name)}</h2>
       <div class="eventTimes"><span>耗时 <b>${f(g.dur, 3)} μs</b></span><span>起点 <b>${f(g.ts - origin(t), 2)} μs</b></span></div>
       </div>
       <div class="relationshipTitle">启动关系</div>
       <div class="launchChain">
       ${node(c?.kind === "user_annotation" ? "CPU 标记" : "CPU 算子", c?.name || "未匹配", cpuLabels[d.cpu_match] || "未记录")}
       ${node("Runtime", l?.name || "未匹配", l ? "Correlation " + (g.corr ?? "—") : d.launch_match === "ambiguous" ? "ID 对应多次启动" : "未匹配启动")}
       <div class="eventStep"><small>GPU</small><strong>当前事件 #${g.event_id}</strong></div>
       </div>`;
    if (l && d.fanout > 1) {
      const shared = document.createElement("button");
      shared.id = "shared";
      shared.textContent = "查看同次启动的 " + d.fanout + " 个事件 →";
      shared.onclick = () =>
        go({ index: state.index, corr: g.corr, event_id: g.event_id });
      element.append(shared);
    }
    if (link) {
      const maxDuration = Math.max(0.001, ...link.events.map((e) => e[2]));
      const peers = document.createElement("div");
      peers.className = "eventPeers";
      peers.innerHTML = `<div class="relationshipTitle">${link.pre ? "同流前驱对比" : "同组通信耗时"}<small>${link.inferred ? "推断组" : "已记录"}</small></div>
      <div class="peerLabel">${esc(link.dim.toUpperCase() + " · " + link.op + " #" + link.ordinal)} · 点击切换 Rank</div>
      ${link.events
        .map(
          ([
            rank,
            id,
            duration,
          ]) => `<button data-rank="${rank}" data-event="${id}" class="${link.pre && link.flagged_ranks?.includes(rank) ? "slowMember" : ""}" aria-pressed="${rank === t.rank}">
      R${rank}<i><b style="width:${(100 * duration) / maxDuration}%"></b></i>${f(duration, 2)} μs</button>`,
        )
        .join("")}`;
      element.append(peers);
    }
    panel.replaceChildren(element, fields, actions);
    if (link && context?.predecessors && (isPredecessor || matched)) {
      const pair = (isPredecessor ? context.events : context.predecessors).find(
        ([rank]) => rank === t.rank,
      );
      if (pair) {
        const toggle = document.createElement("button");
        toggle.id = "pairedKernel";
        toggle.textContent = isPredecessor ? "后续通信 →" : "← 同流前驱";
        toggle.onclick = () =>
          go({ index: state.index, event_id: pair[1] }, true);
        element.querySelector(".eventPeers").append(toggle);
      }
    }
    element.querySelectorAll("[data-rank]").forEach(
      (btn) =>
        (btn.onclick = () => {
          const index = tracks().findIndex(
            (row) => row.side === t.side && row.rank === +btn.dataset.rank,
          );
          if (index >= 0) go({ index, event_id: +btn.dataset.event }, true);
        }),
    );
    if (diagnostic) {
      const origin = document.createElement("div");
      origin.id = "eventOrigin";
      origin.textContent =
        "来自" +
        returnTo.title +
        " · 保留步 " +
        diagnostic.row.step +
        " · Esc 返回";
      element.prepend(origin);
    }
    return item;
  }
  async function render(cite = false) {
    const seq = ++serial;
    evidence = [];
    viewDefault = null;
    const all = tracks();
    if (!all.length) {
      unavailable("没有可查询的 Rank 轨道");
      return;
    }
    if (!state)
      state = {
        index: Math.max(
          0,
          all.findIndex((t) => t.side === "b"),
        ),
      };
    const t = all[state.index];
    let offset = state.offset;
    const focus = state.event_id;
    const w = state.window;
    $("canvas").innerHTML = `<div class="block events">
        <form class="row eventTools" id="eventSearch">
          <button type="button" id="eventBack" title="返回 · Esc">← 返回</button>
          <select id="eventRank" aria-label="运行与 Rank"></select>
          <input id="eventName" type="search" placeholder="搜索 Kernel 名称" aria-label="Kernel 名称" maxlength="256">
          <button>搜索</button><button id="allEvents" type="button">清除筛选</button>
        </form>
        <div class="row eventPage"><small id="eventScope"></small><span class="ml" id="eventHint"></span></div>
        <div id="eventList" class="tableScroll"></div>
        <div class="row eventBottom"><div class="row" id="eventDetail"></div>
          <button class="ml" id="pagePrev">上一页</button><button id="pageNext">下一页</button>
        </div>
      </div>`;
    $("eventHint").textContent = chat
      ? "点击事件添加到对话"
      : "点击事件查看启动关系";
    $("allEvents").hidden = !(w || state.search || state.corr != null);
    all.forEach((v, i) =>
      $("eventRank").add(
        new Option(
          (payload.single ? "" : tp(v.side) + " / ") +
            "Rank " +
            v.rank +
            (state.selected && state.selected[0] <= i && i <= state.selected[1]
              ? " · 已框选"
              : ""),
          i,
        ),
      ),
    );
    $("eventRank").value = state.index;
    $("eventRank").onchange = (e) =>
      go({
        index: +e.target.value,
        window: state.selected ? w : null,
        selected: state.selected,
        search: state.search,
      });
    $("eventBack").hidden = !back.length && !returnTo;
    $("eventBack").onclick = previous;
    $("eventName").value = state.search || "";
    $("eventSearch").onsubmit = (e) => {
      e.preventDefault();
      go({
        ...state,
        search: $("eventName").value.trim(),
        offset: 0,
        event_id: null,
      });
    };
    $("allEvents").onclick = () => go({ index: state.index });
    $("pagePrev").disabled = $("pageNext").disabled = true;
    $("eventScope").textContent = "正在读取源文件，首次访问建立索引…";
    if (!chat) {
      $("inspect").textContent = "正在查询事件…";
      chosen = null;
    }
    try {
      const source = {
        run: payload.comparison[t.side].run,
        file_index: t.file_index,
        version: payload.trace_versions[t.side],
      };
      const data = await loadJSON("/api/analysis/events", {
        ...source,
        offset,
        search: state.search || null,
        corr: state.corr,
        event_id: focus,
        window_us: w?.map((x) => x + origin(t)),
      });
      if (seq !== serial || tab !== 6) return;
      const { detail, rows, more } = data;
      state.offset = offset = data.offset;
      const scope = w
        ? f(w[0], 2) + " – " + f(w[1], 2) + " μs"
        : state.corr != null
          ? "同一启动 · " + state.corr
          : "全文件";
      $("eventScope").textContent =
        scope +
        " · " +
        (rows.length ? offset + 1 + "–" + (offset + rows.length) : "无匹配");
      $("pagePrev").disabled = !offset;
      $("pageNext").disabled = !more;
      for (const [id, n] of [
        ["pageNext", 32],
        ["pagePrev", -32],
      ])
        $(id).onclick = () =>
          go({ ...state, offset: offset + n, event_id: null });
      if (!detail) {
        $("eventList").innerHTML =
          '<div class="noMatches">没有匹配的 GPU 事件，请更换 Rank 或调整搜索条件。</div>';
        if (!chat)
          $("inspect").textContent = "选中事件后，在这里查看启动关系。";
        return;
      }
      const item = drawDetail(detail, t);
      if (chat && cite) addRef(item);
      const visible = [...rows];
      if (!visible.some((e) => e.event_id === detail.gpu.event_id))
        visible.unshift({ ...detail.gpu, pinned: true });
      const maxDuration = Math.max(0.001, ...visible.map((e) => e.dur));
      $("eventList").innerHTML =
        "<table><thead><tr><th>GPU 事件</th><th>Stream</th><th>起点 μs</th><th>耗时 μs</th></tr></thead><tbody>" +
        visible
          .map(
            (e, i) =>
              '<tr tabindex="0" data-row="' +
              i +
              '" class="' +
              (e.event_id === detail.gpu.event_id ? "picked" : "") +
              '"><td title="' +
              esc(e.name) +
              '">' +
              '<div class="eventCell"><span>' +
              (e.pinned ? "固定 · " : "") +
              "#" +
              e.event_id +
              "</span><b>" +
              esc(e.name) +
              "</b></div></td><td>" +
              esc(e.stream ?? "—") +
              "</td><td>" +
              f(e.ts - origin(t), 2) +
              '</td><td><div class="durationCell" style="--duration:' +
              (100 * e.dur) / maxDuration +
              '%">' +
              f(e.dur, 2) +
              "</div>" +
              "</td></tr>",
          )
          .join("") +
        "</tbody></table>";
      $("eventList")
        .querySelectorAll("tbody tr")
        .forEach((row) => {
          row.onclick = () =>
            go({ ...state, event_id: visible[row.dataset.row].event_id }, true);
          row.onkeydown = (e) => {
            if (e.key === "Enter") row.click();
          };
        });
      const active = $("eventList").querySelector(".picked");
      if (active) {
        const list = $("eventList");
        list.scrollTop =
          state.scroll ?? Math.max(0, active.offsetTop - list.clientHeight / 2);
        if (
          active.offsetTop <
            list.scrollTop + list.querySelector("thead").offsetHeight ||
          active.offsetTop + active.offsetHeight >
            list.scrollTop + list.clientHeight
        ) {
          list.scrollTop = Math.max(
            0,
            active.offsetTop - list.clientHeight / 2,
          );
        }
        list.onscroll = () => {
          if (seq === serial && state) state.scroll = list.scrollTop;
        };
      }
    } catch (err) {
      if (seq !== serial || tab !== 6) return;
      $("eventScope").textContent = "读取失败";
      $("eventList").textContent = err.message;
      if (!chat) $("inspect").textContent = "重新分析后再试。";
    }
  }
  document.addEventListener("keydown", (e) => {
    if (
      tab !== 6 ||
      !D ||
      $("pair").hidden ||
      $("help").open ||
      $("library").open ||
      $("runOptions").open ||
      e.target.matches("input,textarea,select") ||
      e.altKey ||
      e.metaKey ||
      e.ctrlKey
    )
      return;
    if (e.key === "Escape") previous();
    if (e.key === "ArrowLeft") $("prior")?.click();
    if (e.key === "ArrowRight") $("following")?.click();
  });
  return {
    reset,
    open,
    render,
    restore(s) {
      state = { ...s };
      back = [];
      returnTo = null;
    },
  };
})();
