const scalingReports = (() => {
  function tabs(id, i) {
    [...$(id).children].forEach((b, j) => {
      if (b.tagName === "BUTTON") b.setAttribute("aria-pressed", i === j);
    });
  }
  function select(id, fn) {
    $(id).onclick = (e) => {
      if (e.target.tagName === "BUTTON")
        fn([...$(id).children].indexOf(e.target));
    };
  }
  function machine(n) {
    let out =
      '<svg class="chip" viewBox="0 0 82 66" aria-hidden="true" fill="none">';
    for (let j = 0; j < n; j++) {
      const y = 43 - j * 5;
      out +=
        '<g transform="translate(1 ' +
        y +
        ')"><path d="M4 7L42 -5 76 5 38 18Z" fill="#233e60" stroke="currentColor" stroke-width=".85"/><path d="M4 7L38 18V22L4 11Z" fill="#14283c" stroke="#5483a6" stroke-width=".55"/><path d="M38 18L76 5V9L38 22Z" fill="#0c1a2c" stroke="currentColor" stroke-width=".6"/><path d="M9 11l12 4M25 16l4 1.3M53 15l16-5" stroke="currentColor" stroke-width="1.3"/></g>';
    }
    return (
      out +
      '<g transform="translate(1 ' +
      (43 - (n - 1) * 5) +
      ')"><path d="M23 6L42 0 57 5 38 11Z" fill="currentColor" fill-opacity=".55" stroke="currentColor"/><path d="M11 7L37 15M47 -1L69 5" stroke="currentColor" stroke-dasharray="2 2"/></g></svg>'
    );
  }
  function plot() {
    const el = $("plot"),
      w = el.clientWidth,
      h = el.clientHeight;
    if (!w || !h) return;
    if (mode && !points.some((p) => !p.blocked.length)) {
      el.innerHTML = "<p>没有足够的可比数据。</p>";
      el.onpointermove = el.onclick = el.onpointerleave = null;
      return;
    }
    const l = 41,
      r = w - 29,
      t = 22,
      b = h - 32,
      base = points[0].unit;
    const ceil = (x) => {
      if (!x) return 1;
      const k = 10 ** Math.floor(Math.log10(x));
      return (Math.ceil((x / k) * 2) * k) / 2;
    };
    const maxY = ceil(
        Math.max(
          ...points.map((p) => (mode ? p.unit : Math.max(p.tp * base, p.tok))),
        ),
      ),
      maxX = ceil(Math.max(...points.map((p) => p.tt || 0)) * 1.08);
    const X = (i) =>
        l +
        (r - l) *
          (mode
            ? points[i].tt / maxX
            : points.length === 1
              ? 0.5
              : i / (points.length - 1)),
      Y = (v) => b - ((b - t) * v) / maxY;
    const val = (i) => (mode ? points[i].unit : points[i].tok),
      coord = (i) => X(i) + "," + Y(val(i)),
      ids = points
        .map((p, i) => i)
        .filter((i) => !mode || !points[i].blocked.length),
      path = ids
        .filter((i) => !mode || points[i].front)
        .map(coord)
        .join(" ");
    const line = (x, y, a, b, cls = "grid") =>
      '<path class="' +
      cls +
      '" d="M' +
      x +
      " " +
      y +
      "L" +
      a +
      " " +
      b +
      '"/>';
    const label = (x, y, s, anchor = "middle", cls = "") =>
      '<text x="' +
      x +
      '" y="' +
      y +
      '" text-anchor="' +
      anchor +
      '" class="' +
      cls +
      '">' +
      s +
      "</text>";
    let svg =
      '<svg width="100%" height="100%" role="img" aria-label="' +
      (mode ? "每卡吞吐与首 token 延迟" : "实际吞吐与线性参考") +
      '"><defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="#48dfec" stop-opacity=".23"/><stop offset="1" stop-color="#47a0ff" stop-opacity=".01"/></linearGradient></defs>';
    for (let i = 0; i <= 4; i++) {
      let v = (i / 4) * maxY;
      svg += line(l, Y(v), r, Y(v)) + label(l - 8, Y(v) + 4, +f(v), "end");
      if (mode) {
        const x = l + ((r - l) * i) / 4;
        svg += line(x, t, x, b) + label(x, b + 20, +f((maxX * i) / 4) + "s");
      }
    }
    if (!mode) {
      svg +=
        '<polygon fill="url(#area)" points="' +
        l +
        "," +
        b +
        " " +
        path +
        " " +
        r +
        "," +
        b +
        '"/><polyline class="ideal" points="' +
        ids.map((i) => X(i) + "," + Y(points[i].tp * base)).join(" ") +
        '"/>';
      ids.forEach((i) => {
        svg +=
          line(X(i), t, X(i), b) + label(X(i), b + 21, "TP" + points[i].tp);
      });
    }
    svg += '<polyline class="actual" points="' + path + '"/>';
    points.forEach((p, i) => {
      if (mode && p.blocked.length) return;
      const x = X(i),
        y = Y(val(i)),
        sel = i === idx,
        col = mode && !p.front ? "#a6b5cd" : "#64f6e5";
      const anchor = x > r - 52 ? "end" : x < l + 44 ? "start" : "middle";
      const ly = y < 36 ? y + 23 : y - 15;
      const dy =
        mode &&
        ids.some(
          (j) =>
            j < i && Math.abs(X(j) - x) < 48 && Math.abs(Y(val(j)) - y) < 28,
        )
          ? ly > y
            ? -35
            : 36
          : 0;
      svg +=
        '<g data-node="' +
        i +
        '" class="' +
        (sel ? "chosen" : "") +
        '">' +
        line(x, y, x, b, "stem") +
        '<circle class="halo" cx="' +
        x +
        '" cy="' +
        y +
        '" r="11" fill="' +
        col +
        '" stroke="' +
        col +
        '"/><circle cx="' +
        x +
        '" cy="' +
        y +
        '" r="4.5" fill="#0a1929" stroke="' +
        col +
        '" stroke-width="2.5"/>' +
        label(x, ly + dy, mode ? "TP" + p.tp : f(p.tok, 0), anchor, "v") +
        "</g>";
    });
    el.innerHTML = svg + '</svg><div id="tip" hidden></div>';
    function hover(e) {
      const box = el.getBoundingClientRect(),
        px = e.clientX - box.left,
        py = e.clientY - box.top;
      const dist = (i) => Math.hypot(px - X(i), mode ? py - Y(val(i)) : 0);
      const i = ids.reduce((a, j) => (dist(a) < dist(j) ? a : j)),
        p = points[i],
        tip = $("tip");
      el.querySelectorAll("[data-node]").forEach((g, j) =>
        g.classList.toggle("hover", j === i),
      );
      $("fleet")
        .querySelectorAll("button")
        .forEach((g, j) => g.classList.toggle("hover", j === i));
      tip.hidden = false;
      tip.innerHTML =
        "<b>TP" +
        p.tp +
        " · " +
        (mode ? (p.front ? "位于前沿" : "被支配") : f(p.tok, 2) + " tok/s") +
        "</b><br>" +
        (mode
          ? "TTFT " + f(p.tt, 2) + " s · 单卡 " + f(p.unit)
          : "相对最低档线性参考 " + sign(p.tok - p.tp * base, 1));
      tip.style.left =
        Math.min(
          w - tip.offsetWidth - 4,
          Math.max(4, X(i) + (X(i) > w / 2 ? -tip.offsetWidth - 15 : 15)),
        ) + "px";
      tip.style.top =
        Math.min(h - tip.offsetHeight - 3, Math.max(2, Y(val(i)) - 35)) + "px";
      return i;
    }
    el.onpointermove = hover;
    el.onclick = (e) => {
      idx = hover(e);
      render();
      hover(e);
    };
    el.onpointerleave = () => {
      $("tip").hidden = true;
      document
        .querySelectorAll(".hover")
        .forEach((g) => g.classList.remove("hover"));
    };
  }
  // Read only the public aggregate report. No deployment path or prompts are uploaded.
  let mode = 0,
    points = [],
    idx = 0,
    report,
    group;
  let original, goal;
  const dc = scalingDecision;
  const modes = {
    gpu: [["rate", "可避免成本 / GPU 小时"]],
    node: [
      ["rentA", "月计费节点小时 A"],
      ["rentB", "月计费节点小时 B"],
      ["rentPrice", "全包价 / 节点小时"],
    ],
    own: [
      ["kwhA", "月 IT 电量 A · kWh"],
      ["kwhB", "月 IT 电量 B · kWh"],
      ["pue", "有效 PUE"],
      ["tariff", "电价 / kWh"],
      ["fixedA", "可选 · 月分摊 A"],
      ["fixedB", "可选 · 月分摊 B"],
    ],
  };
  const number = (id) => $(id).valueAsNumber;
  const format = (n, d = 2) =>
    Number.isFinite(n)
      ? n.toLocaleString("zh-CN", {
          maximumFractionDigits: d,
          minimumFractionDigits: d,
        })
      : "—";
  const ratio = (n) => (Number.isFinite(n) ? format(n * 100) + "%" : "—");
  function panel(cost) {
    $("decisionSlo").hidden = cost;
    $("decisionRoi").hidden = !cost;
    tabs("decisionModes", cost ? 1 : 0);
    $("decision").scrollTop = 0;
    if (cost) showCost();
  }
  function prices() {
    const type = $("billing").value;
    $("priceFields").innerHTML = modes[type]
      .map(
        ([id, name]) =>
          "<label>" +
          name +
          '<input type="number" step="any" min="' +
          (id === "pue" ? 1 : 0) +
          '" id="' +
          id +
          '"></label>',
      )
      .join("");
    $("cashHint").textContent = {
      gpu: "按实际卡时线性付费。CPU、内存和电力如已打包，无需重复计入。各项使用同一币种。",
      node: "按满足同一交付量的实际付费节点小时计算。预留机器未退租时仍计费，空闲 GPU 不直接抵扣账单。",
      own: "输入同周期整机电量，含 CPU、GPU、内存、风扇和待机。设施侧电量填 PUE 1。折旧等固定分摊单列，不进入现金 ROI。",
    }[type];
    clearCosts();
  }
  function clearCosts() {
    for (const key of [
      "otherA",
      "otherB",
      "invest",
      "rentA",
      "rentB",
      "kwhA",
      "kwhB",
      "fixedA",
      "fixedB",
    ])
      if ($(key)) $(key).value = "";
  }
  function showCost() {
    const idA = $("roiA").value,
      idB = $("roiB").value;
    const a = group.instances.get(idA),
      b = group.instances.get(idB);
    $("runTable").hidden = !a && !b;
    $("runRows").innerHTML = [a, b]
      .map((r, i) =>
        r
          ? "<tr><td>" +
            (i ? "B · " : "A · ") +
            esc(r.id) +
            "</td><td>" +
            r.tp +
            "</td><td>" +
            format(r.seconds, 3) +
            "</td><td>" +
            (r.hits == null ? "—" : r.hits + " / " + group.workload.requests) +
            "</td><td>" +
            ratio(r.attainment) +
            "</td><td>" +
            format(r.gpuHours, 5) +
            "</td></tr>"
          : "",
      )
      .join("");
    $("baseHealth").textContent = a
      ? "对照 A · " + dc.health({ ...a, runs: [a] })
      : "";
    const billing = $("billing").value;
    const v = { billing };
    for (const id of [
      "volume",
      "invest",
      "otherA",
      "otherB",
      ...modes[billing].map((x) => x[0]),
    ])
      v[id] = number(id);
    const result = dc.cost(group, idA, idB, v);
    $("scenarioFields").hidden = !!result.reason;
    const {
      reason,
      hours,
      instanceChange,
      net,
      annual,
      roi,
      months,
      allocated,
    } = result;
    const unavailable =
      reason || (!Number.isFinite(hours) && "请填写正整数的月合格请求数。");
    $("cashFields").hidden = !!unavailable;
    $("roiSummary").textContent =
      unavailable ||
      "A → B　·　按月折算预计" +
        (hours >= 0 ? "释放 " : "增加 ") +
        format(Math.abs(hours)) +
        " GPU 小时　·　实测有效吞吐" +
        (instanceChange >= 0 ? "增加 " : "下降 ") +
        ratio(Math.abs(instanceChange)) +
        "。";
    if (unavailable) {
      $("cashResult").replaceChildren();
      return;
    }
    const cards = [
      ["预计月现金节省", format(net)],
      ["首年净收益", format(annual)],
      ["首年现金 ROI", ratio(roi)],
      ["回收期 · 月", format(months)],
    ];
    if (billing === "own") cards.push(["含分摊的月成本差", format(allocated)]);
    $("cashResult").innerHTML =
      cards
        .map(([name, x]) => "<div>" + name + "<strong>" + x + "</strong></div>")
        .join("") +
      "<small>" +
      (!Number.isFinite(net)
        ? "填入对应单价、用量与其他月支出后显示现金差额。"
        : net === 0
          ? "两档现金支出相同。释放的卡时可以用于其他负载。"
          : net < 0
            ? "此情景每月支出增加。"
            : "预估收益，需复验实际部署容量并核对账单。") +
      "</small>";
  }
  function configureCost() {
    const runs = [...group.instances.values()];
    $("runHint").textContent = goal
      ? "TTFT ≤ " +
        goal.ttft_s +
        " s　·　TPOT ≤ " +
        goal.tpot_ms +
        " ms　·　每轮达标率 ≥ " +
        ratio(goal.attainment) +
        "。只用选中的两次实测折算收益。"
      : "请先设置服务目标。";
    for (const id of ["roiA", "roiB"]) {
      $(id).replaceChildren(
        new Option(runs.length ? "选择实验 ID" : "没有有效计时", ""),
        ...runs.map(
          (r) =>
            new Option(
              "TP" +
                r.tp +
                " · " +
                r.id +
                (r.blocked.length
                  ? " · 不可比"
                  : r.passed == null
                    ? " · 未判定"
                    : r.passed
                      ? " · 达标"
                      : " · 未达标"),
              r.id,
            ),
        ),
      );
      $(id).disabled = runs.length === 0;
    }
    clearCosts();
  }
  function updateAssessment() {
    const canEdit = dc.editable(original);
    group = dc.evaluate(original, goal);
    points = group.configurations.map((r) => ({
      ...r,
      tok: r.output_tps,
      unit: r.per_gpu,
      tt: r.ttft_p95_s,
      front: r.frontier,
    }));
    $("sloHint").textContent = canEdit
      ? "修改即重算当前负载的全部轮次。关闭后保留，切换负载恢复报告目标。"
      : "只有汇总值。使用 vap scaling analyze --include-latencies 重新导出可编辑报告。";
    $("sloRows").innerHTML = points
      .map(
        (p) =>
          "<tr><td>TP" +
          p.tp +
          "</td><td>" +
          ratio(p.worst) +
          "</td><td>" +
          format(p.goodput_per_gpu, 4) +
          "</td><td>" +
          format(
            p.goodput_per_gpu > 0 ? 1e6 / 3600 / p.goodput_per_gpu : null,
          ) +
          '</td><td class="' +
          (p.passed ? "good" : "") +
          '">' +
          (p.blocked.length
            ? "不可比"
            : p.passed == null
              ? "未判定"
              : p.passed
                ? "达标"
                : "未达标") +
          "</td></tr>",
      )
      .join("");
    $("sloConclusion").textContent = !goal
      ? "尚未设置服务目标。"
      : group.min_tp
        ? "最少用卡 TP" +
          group.min_tp +
          (group.best_tp ? "　·　每卡有效吞吐最高 TP" + group.best_tp : "")
        : "" +
          (group.status === "unmet"
            ? "当前已测配置均未达标。"
            : "没有足够的可比轮次。");
    $("decisionModes").children[1].disabled = $("toRoi").disabled = false;
    configureCost();
    render();
  }
  const fields = ["sloFirst", "sloToken", "sloRate"];
  function resetGoal() {
    goal = report.goal;
    const editable = dc.editable(original);
    fields.forEach((id, i) => {
      $(id).disabled = !editable;
      $(id).value = goal
        ? [
            goal.ttft_s,
            goal.tpot_ms,
            Number((goal.attainment * 100).toFixed(10)),
          ][i]
        : "";
    });
    $("resetSlo").disabled = !editable;
    updateAssessment();
  }
  $("sloInput").oninput = () => {
    const next = {
      ttft_s: number("sloFirst"),
      tpot_ms: number("sloToken"),
      attainment: number("sloRate") / 100,
    };
    if (!dc.validGoal(next)) {
      $("sloHint").textContent =
        "请填齐延迟上限（≥ 0）和每轮达标率（大于 0，最多 100%）。";
      $("sloRows").replaceChildren();
      $("sloConclusion").textContent = "输入不完整，图表保留上次有效目标。";
      $("decisionModes").children[1].disabled = $("toRoi").disabled = true;
      return;
    }
    goal = next;
    updateAssessment();
  };
  $("resetSlo").onclick = resetGoal;
  $("decision").onclose = () => {
    if (!$("toRoi").disabled) return;
    const last = goal;
    fields.forEach(
      (id, i) =>
        ($(id).value = last
          ? [
              last.ttft_s,
              last.tpot_ms,
              Number((last.attainment * 100).toFixed(10)),
            ][i]
          : ""),
    );
    updateAssessment();
  };
  $("assess").onclick = () => {
    panel(false);
    $("decision").showModal();
  };
  $("closeDecision").onclick = () => $("decision").close();
  select("decisionModes", (i) => panel(i === 1));
  $("toRoi").onclick = () => panel(true);
  $("decisionRoi").oninput = (e) => {
    if (e.target.id === "billing") prices();
    if (["roiA", "roiB", "volume"].includes(e.target.id)) clearCosts();
    showCost();
  };
  function selectGroup() {
    original = report.groups[Number($("workload").value)];
    group = original;
    const w = group.workload;
    $("scope").textContent = [
      w.model,
      w.hardware,
      "并发 " + w.concurrency,
      w.input_tokens + " → " + w.output_tokens + " tokens",
    ].join(" · ");
    idx = Math.max(
      0,
      original.configurations.findIndex(
        (p) => p.tp === original.comparisons[0]?.target_tp,
      ),
    );
    $("decisionScope").textContent = $("scope").textContent;
    $("assess").hidden = false;
    $("billing").value = "gpu";
    $("volume").value = 1000000;
    prices();
    mode = 0;
    resetGoal();
  }
  function render() {
    $("sweep").hidden = false;
    $("unit").textContent = mode
      ? "每卡 tok/s ↑ · TTFT P95 ↓"
      : "输出吞吐 · tok/s";
    $("key").innerHTML = mode
      ? '<span>已测前沿</span><span class="muted">被支配</span>'
      : '<span>各轮平均</span><span class="dash">按 TP' +
        points[0].tp +
        " 线性扩展</span>";
    $("key").innerHTML +=
      '<small class="ml">点击图中数据点或下方配置查看详情</small>';
    tabs("modes", mode);
    $("fleet").innerHTML = points
      .map(
        (p, i) =>
          '<button data-i="' +
          i +
          '" aria-pressed="' +
          (idx === i) +
          '"><div class="hardware">' +
          machine(Math.min(p.tp, 8)) +
          "<b>TP" +
          p.tp +
          "</b></div><strong>" +
          f(p.tok) +
          ' <small>tok/s</small></strong><div class="pass ' +
          (p.passed ? "good" : "") +
          '">' +
          (p.blocked.length
            ? "不可选"
            : p.passed == null
              ? "未设目标"
              : p.passed
                ? "✓ 达标"
                : "未达标") +
          " · " +
          p.runs.length +
          " 轮</div></button>",
      )
      .join("");
    $("limits").textContent = goal
      ? "TTFT ≤ " +
        goal.ttft_s +
        " s　TPOT ≤ " +
        goal.tpot_ms +
        " ms　每轮 ≥ " +
        f(goal.attainment * 100) +
        "%　·　" +
        (group.min_tp
          ? "最少 TP" + group.min_tp
          : group.status === "insufficient_data"
            ? "证据不足"
            : "无达标配置")
      : "未设置服务目标，仅展示观测结果。";
    const p = points[idx],
      row = group.comparisons.find((row) => row.target_tp === p.tp);
    const x = points.find((q) => q.tp === row?.base_tp);
    const stat = (k, v) => "<div>" + esc(k) + "<b>" + esc(v) + "</b></div>";
    const sample = (q) =>
      stat(
        "TP" + q.tp + " · 高 KV 且有等待",
        q.samples ? q.pressure + " / " + q.samples : "无采样",
      );
    const details = (title, rows) =>
      rows.length
        ? "<details><summary>" +
          esc(title) +
          " (" +
          rows.length +
          ")</summary>" +
          rows.map((x) => "<p>" + esc(x) + "</p>").join("") +
          "</details>"
        : "";
    let takeaway = "";
    if (p.blocked.length)
      takeaway = "当前数据不满足比较条件，请先检查下方报告。";
    else if (mode)
      takeaway = p.front
        ? "在已测配置中，没有其他配置同时做到每卡吞吐和首 Token 延迟至少一样好，且有一项更优。"
        : "存在吞吐与延迟表现更好的组合。优先查看前沿配置。";
    else if (row && row.efficiency > 1)
      takeaway =
        x?.samples &&
        p.samples &&
        x.pressure / x.samples > p.pressure / p.samples
          ? "基线在高 KV 占用时更常出现排队。建议固定可用 KV 容量后复测，确认超线性增益的来源。"
          : "吞吐提升超过卡数增幅。先检查基线是否受 KV 容量和排队影响。";
    else if (row)
      takeaway =
        "卡数变为 " +
        f(p.tp / row.base_tp, 2) +
        " 倍，吞吐变为 " +
        f(row.speedup, 2) +
        " 倍。可对比两次运行的通信和空闲时间。";
    else takeaway = "选择另一档配置，查看增加 GPU 后的吞吐变化。";
    $("find").scrollTop = 0;
    $("find").innerHTML =
      '<div class="pair">' +
      (row ? "TP" + row.base_tp + " → " : "") +
      "TP" +
      p.tp +
      "</div><h2>" +
      (p.blocked.length
        ? "不参与选型"
        : row
          ? row.efficiency > 1
            ? "超过相邻档线性参考"
            : "相邻档扩展"
          : "基准配置") +
      "</h2>" +
      (row
        ? '<div class="hero">' +
          f(row.speedup, 3) +
          "×<small>效率 " +
          f(row.efficiency * 100) +
          "%</small></div>"
        : "") +
      '<p class="takeaway">' +
      esc(takeaway) +
      '</p><div class="facts">' +
      stat("每卡吞吐", f(p.unit) + " tok/s") +
      stat("最慢一轮 TTFT P95", p.tt == null ? "—" : f(p.tt, 2) + " s") +
      stat("吞吐极差 / 均值", f(p.spread_pct) + "%") +
      (row
        ? stat("相邻档线性偏差", sign(row.above_linear_tps, 1) + " tok/s")
        : "") +
      '</div><div class="facts">' +
      (x ? sample(x) : "") +
      sample(p) +
      [x, p]
        .filter(Boolean)
        .flatMap((q) =>
          q.decode.map((d) => stat("TP" + q.tp + " · 活跃序列", f(d.active))),
        )
        .join("") +
      "</div>" +
      p.blocked.map((x) => "<p>" + esc(x) + "</p>").join("") +
      '<details class="health"><summary>基线检查 · TP' +
      (x || p).tp +
      "</summary><p>" +
      esc(dc.health(x || p)) +
      "</p><p>" +
      ((x || p).tp === 1
        ? "TP1 可校准单卡计算。缺少多卡定标时，优先复用匹配的通信测量，或补测需要的拓扑，无需固定先跑 TP2。"
        : "先核对组成员、实际分片和通信后端，再判断时间偏差。") +
      "</p></details>" +
      details("报告原文", row?.findings || []) +
      details(
        "各轮测量",
        p.runs.map(
          (r) =>
            r.id +
            " · " +
            f(r.output_tps, 2) +
            " tok/s" +
            (r.attainment == null
              ? ""
              : " · " + f(r.attainment * 100, 2) + "%"),
        ),
      ) +
      details(
        "运行告警",
        p.runs.flatMap((r) => r.warnings.map((t) => r.id + " · " + t)),
      ) +
      details(
        "输入问题",
        report.issues.map((i) => i.id + " · " + i.reason),
      );
    plot();
  }
  $("workload").onchange = selectGroup;
  let version = 0;
  function accept(d) {
    // Keep the previous valid report on screen until this one passes validation.
    if (d.goal && !dc.validGoal(d.goal)) throw Error("目标参数无效");
    if (
      d.schema_version !== 1 ||
      !Array.isArray(d.groups) ||
      !d.groups.length ||
      !Array.isArray(d.issues)
    )
      throw Error("需要有效的 VAP scaling.json v1 和至少一组计时。");
    for (const g of d.groups) {
      if (
        !Array.isArray(g.configurations) ||
        !g.configurations.length ||
        !Array.isArray(g.comparisons) ||
        !g.workload
      )
        throw Error("配置列表缺失");
      for (const p of g.configurations) {
        if (
          !p.runs?.every?.(
            (r) => r.attainment == null || Number.isFinite(r.attainment),
          ) ||
          !Number.isSafeInteger(p.tp) ||
          p.tp < 1 ||
          ![p.output_tps, p.per_gpu].every(
            (x) => Number.isFinite(x) && x > 0,
          ) ||
          !Number.isFinite(p.spread_pct) ||
          !Array.isArray(p.blocked) ||
          !Array.isArray(p.decode) ||
          !Array.isArray(p.runs) ||
          p.runs.some(
            (r) => !Number.isFinite(r.output_tps) || !Array.isArray(r.warnings),
          ) ||
          p.decode.some((x) => !Number.isFinite(x.active)) ||
          (!p.blocked.length && !Number.isFinite(p.ttft_p95_s))
        )
          throw Error("配置缺少测量数据");
      }
      dc.validate(g);
      for (const row of g.comparisons)
        if (
          ![
            row.base_tp,
            row.target_tp,
            row.speedup,
            row.efficiency,
            row.above_linear_tps,
          ].every(Number.isFinite) ||
          !Array.isArray(row.findings)
        )
          throw Error("相邻档对比不完整");
    }
    ++version;
    $("importError").textContent = "";
    report = d;
    $("workload").replaceChildren(
      ...d.groups.map(
        ({ workload: w }, i) =>
          new Option(
            i +
              1 +
              " · " +
              w.model +
              " · C" +
              w.concurrency +
              " · " +
              w.hardware,
            i,
          ),
      ),
    );
    $("workload").hidden = d.groups.length < 2;
    selectGroup();
  }
  $("file").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const current = ++version;
    e.target.value = "";
    try {
      if (file.size > 32 * 1024 * 1024) throw Error("报告超出 32 MiB");
      const d = JSON.parse(await file.text());
      if (current === version) accept(d);
    } catch (err) {
      if (current !== version) return;
      $("importError").textContent =
        "无法导入 · " +
        err.message +
        (points.length ? "。仍显示上一份报告。" : "");
    }
  };
  select("modes", (i) => {
    mode = i;
    render();
  });
  $("fleet").onclick = (e) => {
    const el = e.target.closest("button");
    if (!el) return;
    idx = +el.dataset.i;
    render();
  };
  document.addEventListener("keydown", (e) => {
    if (
      $("lab").hidden ||
      $("sweep").hidden ||
      $("help").open ||
      $("library").open ||
      $("decision").open ||
      e.target.matches("input,select") ||
      !["ArrowLeft", "ArrowRight"].includes(e.key)
    )
      return;
    e.preventDefault();
    idx = Math.max(
      0,
      Math.min(points.length - 1, idx + (e.key === "ArrowRight" ? 1 : -1)),
    );
    render();
    $("fleet").children[idx].focus({ preventScroll: true });
  });
  new ResizeObserver(() => {
    if (points.length && !$("sweep").hidden) plot();
  }).observe($("plot"));
  return { accept, loaded: () => points.length > 0 };
})();
