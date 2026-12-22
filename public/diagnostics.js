// A signal always refers to a retained step in one run, never to an A/B delta.
const signals = (() => {
  const kinds = {
    wait: "通信等待线索",
    compute: "Rank 计算不均衡",
    exposed: "通信暴露较高",
    predecessor: "同流前驱偏慢",
  };
  let side = "b",
    kind = "",
    scroll = 0,
    page = 0;
  const pc = (x) => f(x * 100, 1) + "%";
  const time = (x) => f(x, 2) + " μs";
  function text(row, scan) {
    const d = row.details,
      r = scan.rules[row.kind],
      src = row.source;
    const op = d.op
      ? d.dim.toUpperCase() + " · " + d.op + " #" + d.ordinal
      : "TP 组 " + d.members.join("/");
    const peers = d.inferred ? " · 推断通信组" : "";
    const focus = "峰值步 " + row.step + " · R" + src.rank;
    const body = {
      wait: [
        "组内时长差",
        time(src.duration_us) +
          " − " +
          time(d.shortest_us) +
          "，占最长成员 " +
          pc(d.share),
        "时长差 ≥ " + r.floor_us + " μs 且占最长成员 ≥ " + pc(r.min_share),
        "最短成员耗时作为传输估计。对照各 Rank 的前序计算，不能由最长等待确定责任 Rank。",
      ],
      compute: [
        "计算时间差",
        time(d.observed_us) + "，其他成员中位数 " + time(d.peer_median_us),
        "同一 TP 组最高值超出其余成员中位数 ≥ " +
          pc(r.min_excess) +
          " 且 ≥ " +
          r.floor_us +
          " μs",
        "按计算区间并集统计，选取该 Rank 最长计算事件作示例。先核对实际 token 分布和执行路径。",
      ],
      exposed: [
        "未掩盖通信",
        "占该步 " + pc(d.step_fraction) + "，计算覆盖 " + pc(d.hidden_fraction),
        "暴露 ≥ " +
          r.floor_us +
          " μs 且占步时 ≥ " +
          pc(r.min_step_share) +
          "，覆盖 ≤ " +
          pc(r.max_hidden),
        "仅计匹配的集合通信，重叠区间去重。展示未掩盖时间最长的成员事件。先核对依赖是否允许并行。",
      ],
      predecessor: [
        "前驱时间差",
        time(d.observed_us) + "，其他成员中位数 " + time(d.peer_median_us),
        "在等待线索前，同流同名计算超出其余成员中位数 ≥ " +
          pc(r.min_excess) +
          " 且 ≥ " +
          r.floor_us +
          " μs",
        "距后续通信 " +
          time(d.gap_us) +
          "，通信组时长差 " +
          time(d.wait_spread_us) +
          "。邻接关系不能证明因果。",
      ],
    }[row.kind];
    if (d.flagged_ranks?.length > 1)
      body[1] +=
        "。同一步达标成员 " + d.flagged_ranks.map((r) => "R" + r).join("、");
    return { op: op + peers, focus, body };
  }
  function evidenceFor(row, scan, source, view) {
    const { op, focus, body } = text(row, scan);
    const rows = [
      ["范围", op],
      ["触发", row.hits + " / " + scan.steps + " 步"],
      ["峰值样本", focus],
      [body[0], time(row.metric_us)],
      ["观测", body[1]],
      ["筛查条件", body[2]],
      [
        "源事件",
        "R" + source.rank + " · #" + source.event_id + " · " + source.name,
      ],
    ];
    if (row.related)
      rows.push([
        "关联事件",
        "R" +
          row.related.rank +
          " · #" +
          row.related.event_id +
          " · " +
          row.related.name,
      ]);
    return record(
      kinds[row.kind] + " · " + tp(side),
      payload.comparison[side].run + " · " + $("phase").value,
      rows,
      body[3],
      {
        s: side,
        rank: source.rank,
        eventID: source.event_id,
        diagnostic: {
          row,
          kind,
          side,
          view,
          page,
          scroll: $("findings").scrollTop,
        },
      },
    );
  }
  const impactNote =
    "假设各 Rank 工作量相同，把比其他 Rank 中位数慢至少 5 μs 且慢至少 25% 的前驱同时缩到该中位数。保持间隙和传输耗时不变，分别按上次、本次 All-reduce 同时结束推算最晚到达时间的变化。每处取两者较小值，按全部保留步均摊。仅估算 TP 局部影响，不能跨项相加或推断端到端收益。";
  function settings(x) {
    const t = x.tuning;
    if (t?.status === "different_settings")
      return (
        t.groups
          .map(
            (g) =>
              g.ranks.map((r) => "R" + r).join("/") +
              "　" +
              t.changed.map((k) => k + "=" + g.params[k]).join(" ") +
              "　均值 " +
              time(g.mean_us),
          )
          .join(" ｜ ") +
        "。组间差 " +
        time(t.spread_us) +
        "，配置与耗时的关联尚需对照实验。"
      );
    return (
      {
        same_settings: "已记录的调优参数相同",
        unresolved: "配置不全或无法唯一关联",
      }[t?.status] || "仅有 Trace，缺少可关联的配置"
    );
  }
  function shiftText(x) {
    return x?.paired_us == null
      ? "无法估算"
      : time(x.paired_us) + "/步 · " + f(x.step_pct, 3) + "% 步时";
  }
  function impactStats(x) {
    if (x.paired_us == null) return "缺少完整同流链或有重叠";
    return (
      "各处最大缩短量的每步合计 " +
      time(x.raw_us) +
      " · 按上次结束 " +
      time(x.previous_us) +
      " · 按本次结束 " +
      time(x.current_us) +
      " · 同名前驱可用 " +
      x.eligible +
      "/" +
      x.seen +
      " 处 · 两种估计均为正 " +
      x.supported_steps +
      "/" +
      x.steps +
      " 步" +
      (x.inferred ? " · 推断通信组" : "")
    );
  }
  function impactList(scan) {
    const rows = scan.impact?.items;
    if (!rows?.length) return "";
    return (
      '<details class="tunePanel impactList"><summary>TP 通信前驱 · 优先排查 ' +
      rows.length +
      " 项" +
      (scan.impact.count > rows.length
        ? "（共 " + scan.impact.count + " 项）"
        : "") +
      "</summary><p>按局部影响估算排序，覆盖当前阶段全部保留步。</p>" +
      rows
        .map(
          (x, i) =>
            '<div class="impactItem"><code>' +
            esc(x.kernel) +
            "</code><strong>" +
            shiftText(x) +
            "</strong><small>TP " +
            x.members.join("/") +
            " · " +
            esc(settings(x)) +
            "</small><small>" +
            impactStats(x) +
            '</small><button data-impact="' +
            i +
            '">查看第 ' +
            x.example.step +
            " 步 · All-reduce #" +
            x.example.ordinal +
            " ↗</button></div>",
        )
        .join("") +
      "<p>" +
      impactNote +
      "</p></details>"
    );
  }
  function impactDelta(data, peer) {
    if (!peer) return "";
    const [a, b] = (side === "b" ? [peer, data] : [data, peer]).map(
      (d) => d.impact?.kernel,
    );
    if (
      a?.paired_us == null ||
      b?.paired_us == null ||
      a.sampled_steps !== a.steps ||
      b.sampled_steps !== b.steps
    )
      return "";
    const shift = b.paired_us - a.paired_us,
      duration = b.step_us - a.step_us;
    const delta = (x) => (x > 0 ? "+" : "") + time(x);
    return (
      "B − A　GPU 平均步时 " +
      delta(duration) +
      "　·　同名局部估算 " +
      delta(shift) +
      "/步" +
      (shift * duration < 0 ? "　·　两项变化方向相反" : "")
    );
  }
  function impactPanel(data, peer, label, other) {
    const rows = [
      [data, label],
      [peer, other],
    ].filter(([d]) => d?.impact?.kernel);
    if (!rows.length) return "";
    return (
      '<section class="impactCard"><strong>TP 同步点能提前多少？</strong><span>局部估算 · 非实测收益</span>' +
      rows
        .map(
          ([d, s]) =>
            '<div class="impactLine"><b>' +
            esc(s) +
            "</b><span>本处 #" +
            d.collective.ordinal +
            "　" +
            shiftText(d.impact.slot) +
            "</span><span>同名合计　<strong>" +
            shiftText(d.impact.kernel) +
            "</strong></span></div>",
        )
        .join("") +
      (impactDelta(data, peer)
        ? '<div class="impactDelta">' + esc(impactDelta(data, peer)) + "</div>"
        : "") +
      "<details><summary>计算依据 · " +
      esc(settings(data.impact.kernel)) +
      "</summary>" +
      rows
        .map(
          ([d, s]) =>
            "<p>" +
            esc(s) +
            "　#" +
            d.collective.ordinal +
            "　" +
            impactStats(d.impact.slot) +
            "<br>同名合计　" +
            impactStats(d.impact.kernel) +
            "<br>" +
            esc(settings(d.impact.kernel)) +
            "</p>",
        )
        .join("") +
      "<p>" +
      impactNote +
      "</p></details></section>"
    );
  }
  function impactCitation(d) {
    const x = d.impact;
    if (!x?.kernel) return [];
    return [
      [
        d.run + " · TP 局部估算",
        "#" +
          d.collective.ordinal +
          " " +
          shiftText(x.slot) +
          "，同名合计 " +
          shiftText(x.kernel) +
          "。" +
          impactStats(x.kernel) +
          "。" +
          settings(x.kernel),
      ],
      ["假设", impactNote],
    ];
  }

  const tuningLabels = {
    different: "调优参数有差异",
    binary_only: "二进制不同，已知参数未显示差异",
    incomplete: "记录不完整",
    consistent: "已记录配置一致",
    replica_unresolved: "无法唯一关联 DP 副本",
  };
  const cacheLabels = {
    missing: "未找到",
    ambiguous: "多份候选",
    metadata_only: "仅元数据",
    conflict: "记录冲突",
    linked: "已关联",
  };
  const cacheScope = "仅反映编译缓存。请核对实际派发和输入形状。";
  function tuningTable(t) {
    if (!t.members.length)
      return '<p class="note">请在筛查列表中按 DP 查看缓存。</p>';
    const keys = [
      ...new Set(t.members.flatMap((m) => Object.keys(m.params || {}))),
    ];
    return (
      '<div class="tuneScroll"><table><thead><tr><th>Rank</th>' +
      keys
        .map(
          (k) =>
            '<th class="' +
            (t.changed.includes(k) ? "cost" : "") +
            '">' +
            esc(k) +
            "</th>",
        )
        .join("") +
      "<th>二进制 ID</th></tr></thead><tbody>" +
      t.members
        .map(
          (m) =>
            "<tr><td>R" +
            m.rank +
            "</td>" +
            keys
              .map(
                (k) =>
                  '<td class="' +
                  (t.changed.includes(k) ? "cost" : "") +
                  '">' +
                  (m.params?.[k] ?? "—") +
                  "</td>",
              )
              .join("") +
            '<td title="' +
            esc(m.sha256 || "") +
            '">' +
            (m.source === "linked"
              ? esc(m.sha256.slice(0, 9))
              : cacheLabels[m.source]) +
            "</td></tr>",
        )
        .join("") +
      "</tbody></table></div>"
    );
  }
  function tuningSummary(info) {
    if (!info) return "";
    return (
      '<details class="tunePanel"><summary>调优缓存 · ' +
      info.count +
      " 项差异 / " +
      info.checked +
      " 项</summary><p>" +
      esc(cacheScope) +
      " 按 DP 分组，覆盖全部阶段。</p>" +
      info.findings
        .map(
          (t) =>
            "<details><summary><code>" +
            esc(t.kernel) +
            "</code><small>DP " +
            t.dp +
            " · " +
            t.matched +
            "/" +
            t.members.length +
            " 个 Rank · " +
            esc(t.changed.join(" / ") || tuningLabels[t.status]) +
            "</small></summary>" +
            tuningTable(t) +
            "</details>",
        )
        .join("") +
      "<p>" +
      info.incomplete +
      " 项证据不足。横向滚动可查看完整配置。</p></details>"
    );
  }
  function tuningDetail(d, s) {
    if (!d.autotune)
      return d.name.startsWith("triton_")
        ? "<div><strong>调优缓存</strong><span>" +
            esc(s) +
            " · 本次采集没有可关联的缓存</span></div>"
        : "";
    const t = d.autotune;
    return (
      '<div><strong>调优缓存</strong><details class="tuneDetail"><summary>' +
      esc(s) +
      " · " +
      esc(tuningLabels[t.status]) +
      (t.members.length
        ? "　" +
          t.matched +
          "/" +
          t.members.length +
          " 个 Rank · " +
          t.variants +
          " 个版本"
        : "") +
      "</summary>" +
      tuningTable(t) +
      "<small>" +
      cacheScope +
      "</small></details></div>"
    );
  }
  function tuningCitation(d) {
    const t = d.autotune;
    if (!t) return [];
    return [
      [d.run + " · 调优缓存", tuningLabels[t.status] + "。" + cacheScope],
      ...t.members.map((m) => [
        "R" + m.rank + " · " + cacheLabels[m.source],
        (m.sha256?.slice(0, 12) ?? "—") + " " + JSON.stringify(m.params || {}),
      ]),
    ];
  }
  async function investigate(ev) {
    const dialog = document.createElement("dialog");
    dialog.className = "probe";
    dialog.setAttribute("aria-label", "Kernel 调查");
    dialog.innerHTML =
      '<div class="row"><strong>Kernel 调查</strong><button class="ml quiet">关闭　Esc</button></div><div class="probeBody" aria-live="polite">正在核对各 Rank 的原始事件和全文件样本…</div>';
    const box = dialog.querySelector(".probeBody");
    dialog.querySelector("button").onclick = () => dialog.close();
    dialog.onkeydown = (e) => e.stopPropagation();
    dialog.onclose = () => dialog.remove();
    document.body.append(dialog);
    dialog.showModal();
    const other = ev.s === "b" ? "a" : "b",
      direct = !ev.diagnostic,
      scan = direct ? null : D.diagnostics?.[other],
      selected = ev.diagnostic?.row ?? {
        source: { rank: ev.rank, event_id: ev.eventID },
      };
    const matches = [
      ...(scan?.items || []),
      ...(scan?.additional || []),
    ].filter(
      (r) =>
        r.kind === "predecessor" &&
        r.source.name === selected.source.name &&
        ["op", "ordinal", "dim", "nelems"].every(
          (k) => r.details[k] === selected.details[k],
        ) &&
        JSON.stringify(r.details.members) ===
          JSON.stringify(selected.details.members),
    );
    const query = (s, row) =>
      loadJSON("/api/analysis/investigate", {
        run_dir: payload.comparison[s].run,
        version: payload.trace_versions[s],
        phase: ev.phase,
        rank: row.source.rank,
        event_id: row.source.event_id,
        ...(direct ? { scope: "representative" } : {}),
      });
    const label = (s) =>
      payload.single ? "当前运行" : s === "b" ? "目标 B" : "基线 A";
    const ratio = (x) => (x == null ? "—" : f(x) + "×");
    let data,
      peer,
      active = ev.rank;
    try {
      data = await query(ev.s, selected);
    } catch (e) {
      box.textContent = e.message;
      return;
    }
    if (!dialog.open) return;
    const rows = data.members,
      c = data.collective;
    const collective =
      c.dim === "gpu"
        ? "GPU 结束"
        : c.dim.toUpperCase() + " · " + c.op + " #" + c.ordinal;
    const comparison = matches.length === 1;
    const confidence = {
      missing: "未采集",
      partial: "部分缺失",
      different: "存在差异",
      equal: "已记录值相同",
    };
    const fields = Object.entries(data.geometry)
      .map(([k, v]) => k + " " + confidence[v])
      .join("　");
    const overlap = (m) =>
      m.overlapping == null ? "未知" : m.overlapping + " / " + m.count;
    const hits = (d) =>
      direct
        ? "代表步 · " + d.members.length + " 个 Rank"
        : d.hits + " / " + d.steps + " 步";
    function draw() {
      const max = Math.max(
        ...rows.map((m) => m.duration_us),
        ...rows.map((m) => m.median_us),
        ...(peer?.members.map((m) => m.median_us) || []),
      );
      const bar = (x, cls) =>
        '<div class="probeBar ' +
        cls +
        '"><i style="width:' +
        (100 * x) / (max || 1) +
        '%"></i><b>' +
        f(x, 3) +
        "</b></div>";
      const ctx = ev.gapContext;
      const context = ctx
        ? ctx.ideal == null
          ? "未找到可比的理想参考。以下为本次调用的实测线索。"
          : ctx.rule +
            " · " +
            ctx.base +
            " → " +
            data.run +
            " · 参考 " +
            time(ctx.ideal) +
            "，R" +
            ev.rank +
            " 实测 " +
            time(ctx.actual) +
            "，偏差 " +
            sign(ctx.actual - ctx.ideal) +
            " μs。" +
            (rows.every((m) => m.duration_us > ctx.ideal)
              ? "各匹配 Rank 均高于参考，优先核查切分形状、算子实现与参考假设。"
              : ctx.spread > 0
                ? "各 Rank 表现不一致，优先核对负载分配、启动形状与跨流重叠。"
                : "实测未超过参考。") +
            (ctx.slack > 0 ? " 此路径有余量，局部优化可能被其他工作覆盖。" : "")
        : "";
      box.innerHTML =
        (context ? '<p class="kgContext">' + esc(context) + "</p>" : "") +
        '<div class="probeTag">' +
        esc(
          label(ev.s) +
            "　·　" +
            data.phase +
            "　/　" +
            collective +
            (c.inferred ? "　·　通信组由拓扑推断" : ""),
        ) +
        "</div>" +
        "<h2>" +
        esc(data.name) +
        "</h2>" +
        '<div class="row probeMetric"><b>' +
        ratio(data.peak_ratio) +
        "</b>第 " +
        data.step +
        " 步 · 最慢 / 最快 <span>同名中位数之比　" +
        ratio(data.median_ratio) +
        (direct
          ? '</span><span class="ml">'
          : '</span><span class="ml">前驱线索命中　') +
        hits(data) +
        "</span></div>" +
        '<div class="probeTable"><table><thead><tr><th>Rank</th><th>第 ' +
        data.step +
        " 步 · μs</th><th>" +
        label(ev.s) +
        " 中位 · μs</th>" +
        (peer ? "<th>" + label(other) + " 中位 · μs</th>" : "") +
        "<th>" +
        label(ev.s) +
        " 重叠 / 总数</th><th>紧邻通信间隔 · μs</th></tr></thead><tbody>" +
        rows
          .map((m) => {
            const baseline = peer?.members.find((x) => x.rank === m.rank);
            return (
              '<tr data-member="' +
              m.rank +
              '"><td><button>R' +
              m.rank +
              "</button></td><td>" +
              bar(m.duration_us, "peak") +
              "</td><td>" +
              bar(m.median_us, "typical") +
              "</td>" +
              (peer
                ? "<td>" +
                  (baseline
                    ? '<div title="' +
                      esc(label(other) + " 重叠 / 总数　" + overlap(baseline)) +
                      '">' +
                      bar(baseline.median_us, "other") +
                      "</div>"
                    : "—") +
                  "</td>"
                : "") +
              "<td>" +
              overlap(m) +
              "</td><td>" +
              (m.immediate ? sign(m.following.gap_us, 3) : "—") +
              "</td></tr>"
            );
          })
          .join("") +
        "</tbody></table></div>" +
        '<div class="row probeHint"><span>中位数和重叠次数取自每个 Rank 的完整文件，含所有阶段。</span>' +
        (peer
          ? '<span class="ml">' +
            label(other) +
            " 命中 " +
            hits(peer) +
            " · 同序号仅供参照</span>"
          : comparison
            ? '<button class="ml" data-compare>＋ 对照' +
              label(other) +
              "</button>"
            : payload.single || direct
              ? ""
              : '<span class="ml">未找到唯一对照</span>') +
        "</div>" +
        '<div class="probeTrack"></div>' +
        impactPanel(data, peer, label(ev.s), label(other)) +
        '<div class="probeChecks"><div><strong>跨流检查</strong>' +
        esc(data.observation) +
        "</div><div><strong>启动参数</strong>" +
        esc(fields) +
        "</div>" +
        tuningDetail(data, label(ev.s)) +
        (peer ? tuningDetail(peer, label(other)) : "") +
        "<div><strong>证据边界</strong>" +
        esc(data.limits) +
        "</div><div><strong>下一步</strong>" +
        esc(data.next_tests.join(" ")) +
        "</div></div>" +
        '<div class="row"><button class="ml" data-open>打开原始事件 ↗</button><button data-attach>＋ 加入对话</button></div>';
      const compare = box.querySelector("[data-compare]");
      if (compare)
        compare.onclick = async () => {
          compare.disabled = true;
          compare.textContent = "正在核对…";
          try {
            const result = await query(other, matches[0]);
            if (!dialog.open) return;
            if (result.name !== data.name) throw Error("Kernel 名称不匹配");
            peer = result;
            draw();
          } catch (e) {
            compare.textContent = "重试对照";
            compare.disabled = false;
            compare.title = e.message;
          }
        };
      const buttons = box.querySelectorAll("tr[data-member]");
      buttons.forEach(
        (t) =>
          (t.onclick = () => {
            active = +t.dataset.member;
            detail();
          }),
      );
      function detail() {
        const m = rows.find((x) => x.rank === active);
        buttons.forEach((t) =>
          t
            .querySelector("button")
            .setAttribute("aria-pressed", String(+t.dataset.member === active)),
        );
        const gap = (n) => (n ? sign(n.gap_us) + " μs" : "—");
        const node = (caption, name, id) =>
          '<div title="' +
          esc(name) +
          '"><small>' +
          esc(caption) +
          "</small><b>" +
          esc(name) +
          "</b><small>" +
          (id == null ? "" : "#" + id) +
          "</small></div>";
        const params = Object.entries(m.geometry)
          .map(([k, v]) => k + " " + v)
          .join(" · ");
        box.querySelector(".probeTrack").innerHTML =
          '<div class="probeFlow">' +
          node(
            "同流前序 · 间隔 " + gap(m.previous),
            m.previous?.name || "未知",
            m.previous?.event_id,
          ) +
          node(
            "R" +
              m.rank +
              " / S" +
              (m.stream ?? "—") +
              "　·　" +
              time(m.duration_us),
            data.name,
            m.event_id,
          ) +
          node(
            "同流后续 · 间隔 " + gap(m.following),
            m.immediate ? collective : m.following?.name || "未知",
            m.following?.event_id,
          ) +
          "</div>" +
          '<div class="probeHint">' +
          esc(
            (m.launch || "启动未确认") +
              (m.fanout ? " · 关联 " + m.fanout + " 个 GPU 事件" : "") +
              "　/　本次跨流重叠 " +
              (m.overlap_us == null ? "未知" : time(m.overlap_us)) +
              (m.concurrent.length
                ? " · " +
                  m.concurrent
                    .map(
                      (x) => "S" + x.stream + " #" + x.event_id + " " + x.name,
                    )
                    .join(" / ")
                : "") +
              (params ? "　/　" + params : ""),
          ) +
          "</div>";
      }
      detail();
      box.querySelector("[data-open]").onclick = () => {
        dialog.close();
        eventBrowser.open({
          ...ev,
          rank: active,
          eventID: rows.find((x) => x.rank === active).event_id,
        });
      };
      box.querySelector("[data-attach]").onclick = () => {
        const evidence = [
          ...ev.rows,
          ["启动参数", fields],
          ["中位数与跨流重叠范围", "各 Rank 全文件同名 GPU 事件，所有阶段"],
        ];
        if (impactDelta(data, peer))
          evidence.push(["步时对照", impactDelta(data, peer)]);
        for (const d of [data, peer].filter(Boolean)) {
          evidence.push([
            d.run + " · " + collective,
            hits(d) +
              " · 第 " +
              d.step +
              " 步最慢 / 最快 " +
              ratio(d.peak_ratio),
          ]);
          evidence.push(...impactCitation(d), ...tuningCitation(d));
          for (const m of d.members)
            evidence.push([
              "R" + m.rank + " #" + m.event_id,
              time(m.duration_us) +
                "，中位 " +
                time(m.median_us) +
                "，跨流重叠 " +
                overlap(m) +
                "，" +
                (m.immediate
                  ? "至通信 " + time(m.following.gap_us)
                  : "未确认紧邻通信") +
                "，" +
                (m.launch || "启动未知") +
                " × " +
                (m.fanout ?? "—") +
                " " +
                JSON.stringify(m.geometry),
            ]);
        }
        addRef({
          ...ev,
          title: "Kernel 调查 · " + collective + (peer ? " · A/B" : ""),
          rows: evidence,
          body: data.observation + data.limits + data.next_tests.join(" "),
        });
        dialog.close();
        setChat(true);
        $("ask").focus();
      };
    }
    draw();
  }
  function show() {
    const scan = D.diagnostics?.[side],
      container = $("findings");
    if (!scan?.items) {
      container.innerHTML = "<p>当前报告没有逐步筛查数据，请重新解析。</p>";
      return;
    }
    const extra = (scan.additional || []).filter(
      (r) => !kind || r.kind === kind,
    );
    const items =
      page === 0
        ? scan.items.filter((r) => !kind || r.kind === kind)
        : extra.slice((page - 1) * 8, page * 8);
    const last = Math.ceil(extra.length / 8);
    const warning = [];
    if (scan.steps < 3) warning.push("样本不足三步，暂不判断是否重复。");
    if (!scan.coverage.steps_with_matches)
      warning.push("无完整匹配的通信组，无法核对等待和掩盖。");
    if (!scan.coverage.tp_group_steps) warning.push("无可比较的 TP 成员。");
    if (!scan.coverage.comparable_predecessors && kind === "predecessor")
      warning.push("没有可比较的同流同名前驱。");
    const reports = payload.comparison.findings || [];
    const total = kind ? scan.counts[kind] || 0 : scan.total;
    container.innerHTML =
      '<div class="signalHead">' +
      (payload.single
        ? ""
        : pill(["基线 A", "目标 B"], side === "b" ? 1 : 0, "scanSource")) +
      '<select id="scanKind" aria-label="筛查项">' +
      Object.entries({ "": "全部线索", ...kinds })
        .map(([k, n]) => '<option value="' + k + '">' + n + "</option>")
        .join("") +
      "</select></div>" +
      '<p class="scanCaption">' +
      esc(tp(side)) +
      " · " +
      scan.steps +
      " 个保留步 · 本页 " +
      items.length +
      " / " +
      total +
      " 项</p>" +
      (last
        ? '<div class="row scanPages"><button id="scanPrev" ' +
          (page === 0 ? "disabled" : "") +
          ">上一页</button><small>" +
          (page === 0 ? "重点线索" : page + 1 + " / " + (last + 1)) +
          '</small><button id="scanNext" ' +
          (page >= last ? "disabled" : "") +
          ">" +
          (page === 0 ? "更多线索" : "下一页") +
          "</button></div>"
        : "") +
      (total > items.length + extra.length && page === 0
        ? "<p>每类最多保留 " + scan.max_per_kind + " 项。</p>"
        : "") +
      impactList(scan) +
      tuningSummary(payload.autotune?.[side]) +
      warning.map((w) => '<p class="cost">' + w + "</p>").join("") +
      (items.length
        ? items
            .map((row, i) => {
              const { focus, op, body } = text(row, scan);
              return (
                '<article class="signal"><div class="row"><strong>' +
                kinds[row.kind] +
                '</strong><span class="ml ' +
                (row.repeated ? "cost" : "") +
                '">' +
                (row.repeated ? "重复" : "观察") +
                " " +
                row.hits +
                "/" +
                scan.steps +
                '</span></div><div class="signalMetric">' +
                time(row.metric_us) +
                "<small>峰值 · " +
                body[0] +
                '</small></div><div class="signalMeter"><i style="width:' +
                (row.hits / scan.steps) * 100 +
                '%"></i></div><p>' +
                esc(op) +
                "<br>" +
                esc(focus) +
                " · " +
                esc(body[1]) +
                "</p>" +
                "<details><summary>判定依据与复查</summary><p>" +
                esc(body[2]) +
                "。" +
                esc(body[3]) +
                "</p><p>" +
                esc(row.source.name) +
                "</p></details>" +
                '<div class="row"><button data-see="' +
                i +
                '">' +
                {
                  wait: "最长成员",
                  predecessor: "前驱事件",
                  compute: "计算示例",
                  exposed: "通信示例",
                }[row.kind] +
                " ↗</button>" +
                (row.related
                  ? '<button data-related="' +
                    i +
                    '">' +
                    (row.kind === "wait" ? "最短成员" : "后续通信") +
                    " ↗</button>"
                  : "") +
                '<button class="ml quiet" data-cite="' +
                i +
                '">＋ 引用</button></div>' +
                (row.kind === "predecessor"
                  ? '<button data-investigate="' +
                    i +
                    '">调查 Kernel　↗</button>'
                  : "") +
                "</article>"
              );
            })
            .join("")
        : "<p>当前筛查条件下没有命中。</p>") +
      '<p class="scanCaption">首页每类最多展示 ' +
      scan.per_kind_limit +
      " 项，优先重复出现的线索。峰值按单步统计，不可加总为收益。</p>" +
      '<details class="legacy"><summary>原有对比报告 · ' +
      reports.length +
      "</summary>" +
      reports
        .map(
          (x) =>
            '<div class="step"><div><strong>' +
            esc(x.kind) +
            "</strong><p>" +
            esc(x.text) +
            "</p></div></div>",
        )
        .join("") +
      "</details>";
    if (last) {
      $("scanPrev").onclick = () => {
        page--;
        scroll = 0;
        show();
      };
      $("scanNext").onclick = () => {
        page++;
        scroll = 0;
        show();
      };
    }
    container.querySelectorAll("[data-impact]").forEach(
      (btn) =>
        (btn.onclick = () => {
          const x = scan.impact.items[+btn.dataset.impact],
            ex = x.example;
          eventBrowser.open(
            record(
              "TP 局部影响 · " + tp(side),
              payload.comparison[side].run + " · " + $("phase").value,
              [
                [x.kernel, shiftText(x)],
                ["估算依据", impactStats(x)],
                ["配置", settings(x)],
              ],
              impactNote,
              {
                s: side,
                rank: ex.rank,
                eventID: ex.event_id,
                diagnostic: {
                  row: ex,
                  kind,
                  side,
                  view: "impact",
                  page,
                  scroll: container.scrollTop,
                },
              },
            ),
          );
        }),
    );
    $("scanKind").value = kind;
    $("scanKind").onchange = (e) => {
      page = 0;
      kind = e.target.value;
      scroll = 0;
      show();
    };
    if (!payload.single)
      handlePill("scanSource", (i) => {
        page = 0;
        side = i ? "b" : "a";
        scroll = 0;
        show();
      });
    container.querySelectorAll("[data-see],[data-related],[data-cite]").forEach(
      (btn) =>
        (btn.onclick = () => {
          const { see, related, cite } = btn.dataset,
            row = items[+(see ?? related ?? cite)];
          const ev = evidenceFor(
            row,
            scan,
            related != null ? row.related : row.source,
            related != null ? "related" : "source",
          );
          if (cite != null) {
            addRef(ev);
            setChat(true);
            $("ask").focus();
            return;
          }
          eventBrowser.open(ev);
        }),
    );
    container.querySelectorAll("[data-investigate]").forEach(
      (btn) =>
        (btn.onclick = () => {
          const row = items[+btn.dataset.investigate];
          investigate(evidenceFor(row, scan, row.source, "source"));
        }),
    );
    container.scrollTop = scroll;
  }
  function reset() {
    page = 0;
    side = "b";
    kind = "";
    scroll = 0;
    const shown = ["a", "b"].reduce(
      (sum, key) => sum + (D.diagnostics?.[key]?.items?.length || 0),
      0,
    );
    $("notes").textContent = "分析发现" + (shown ? " · " + shown : "");
    $("notes").title = "当前阶段的重点线索数";
    show();
  }
  function resume(r) {
    const data = r.diagnostic;
    side = data.side;
    page = data.page;
    kind = data.kind;
    scroll = data.scroll;
    if (r.tab !== 6) openTab(r.tab);
    show();
    if (data.view === "impact") {
      const list = document.querySelector("#findings .impactList");
      if (list) list.open = true;
      $("findings").scrollTop = scroll;
    }
    $("notes").click();
  }
  return { reset, resume, investigate };
})();
