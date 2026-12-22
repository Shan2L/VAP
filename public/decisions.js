// Pure, locally testable calculations for the fixed-length, single-instance TP report.
const scalingDecision = (() => {
  const finite = Number.isFinite;
  const nonnegative = (n) => finite(n) && n >= 0;
  const validGoal = (g) =>
    g &&
    nonnegative(g.ttft_s) &&
    nonnegative(g.tpot_ms) &&
    finite(g.attainment) &&
    g.attainment > 0 &&
    g.attainment <= 1;
  function validate(group) {
    const seen = new Set();
    for (const p of group.configurations) {
      if (seen.has(p.tp)) throw Error("同一负载存在重复 TP 配置");
      seen.add(p.tp);
      for (const r of p.runs) {
        if (!("latency_pairs_s_ms" in r)) continue;
        const a = r.latency_pairs_s_ms;
        if (
          !Array.isArray(a) ||
          !a.length ||
          a.length !== group.workload.requests ||
          !finite(r.seconds) ||
          r.seconds <= 0 ||
          !a.every(
            (pair) =>
              Array.isArray(pair) &&
              pair.length === 2 &&
              pair.every(nonnegative),
          )
        )
          throw Error("TTFT / TPOT 请求对不完整或计时无效，请重新导出报告");
      }
    }
  }
  function editable(group) {
    const rows = group.configurations.filter((p) => !p.blocked.length);
    return (
      rows.length > 0 &&
      rows.every(
        (p) =>
          p.runs.length &&
          p.runs.every((r) => Array.isArray(r.latency_pairs_s_ms)),
      )
    );
  }
  function evaluate(group, goal) {
    if (goal != null && !validGoal(goal)) throw Error("服务目标无效");
    const recalc = editable(group);
    const instances = new Map();
    const requests = group.workload.requests;
    const ids = new Map();
    for (const p of group.configurations)
      for (const r of p.runs) ids.set(r.id, (ids.get(r.id) || 0) + 1);
    // Earlier v1 reports only exported timed runs and omitted their role.
    const measured = (r) =>
      (r.role === undefined || r.role === "timed") &&
      typeof r.id === "string" &&
      r.id.trim() &&
      ids.get(r.id) === 1 &&
      String(r.repeat ?? "").trim() &&
      finite(r.seconds) &&
      r.seconds > 0;
    const expected = new Set(
      group.configurations.flatMap((p) => p.runs.map((r) => r.repeat)),
    );
    const configurations = group.configurations.map((p) => {
      const blocked = [...p.blocked];
      const rounds = new Set(p.runs.map((r) => r.repeat));
      if (
        !blocked.length &&
        (rounds.size < 2 ||
          rounds.size !== p.runs.length ||
          rounds.size !== expected.size ||
          new Set(p.runs.map((r) => r.id)).size !== p.runs.length)
      )
        blocked.push("缺少完整、独立的重复轮");
      if (!p.runs.every(measured)) blocked.push("实验 ID 不唯一或缺少有效计时");
      const runs = p.runs.map((r) => {
        const hits = !goal
          ? null
          : recalc
            ? r.latency_pairs_s_ms?.reduce(
                (n, [t, p]) =>
                  n + Number(t <= goal.ttft_s && p <= goal.tpot_ms),
                0,
              )
            : r.hits;
        if (
          !Number.isSafeInteger(requests) ||
          requests <= 0 ||
          !Number.isSafeInteger(hits) ||
          hits < 0 ||
          hits > requests ||
          (!recalc && r.attainment !== hits / requests)
        )
          return { ...r, hits: null, attainment: null, goodput_per_gpu: null };
        return {
          ...r,
          hits,
          attainment: hits / requests,
          goodput_per_gpu: hits / r.seconds / p.tp,
        };
      });
      const complete =
        !!goal &&
        runs.length > 0 &&
        runs.every((r) => nonnegative(r.attainment) && r.attainment <= 1);
      const worst = complete
        ? Math.min(...runs.map((r) => r.attainment))
        : null;
      const goodput =
        complete &&
        !blocked.length &&
        runs.every((r) => nonnegative(r.goodput_per_gpu))
          ? runs.reduce((s, r) => s + r.goodput_per_gpu, 0) / runs.length
          : null;
      const passed =
        complete && !blocked.length ? worst >= goal.attainment : null;
      for (const r of runs) {
        if (!measured(r)) continue;
        instances.set(r.id, {
          ...r,
          tp: p.tp,
          passed,
          blocked,
          gpuHours: (r.seconds * p.tp) / 3600,
        });
      }
      return {
        ...p,
        runs,
        blocked,
        worst,
        goodput_per_gpu: goodput,
        passed,
      };
    });
    const options = configurations
      .filter((p) => p.passed)
      .sort((x, y) => x.tp - y.tp);
    const best = options
      .filter((p) => p.goodput_per_gpu > 0)
      .sort((x, y) => y.goodput_per_gpu - x.goodput_per_gpu)[0];
    return {
      ...group,
      instances,
      configurations,
      min_tp: options[0]?.tp ?? null,
      best_tp: best?.tp ?? null,
      status: !goal
        ? "descriptive"
        : options.length
          ? "met"
          : configurations.some((p) => p.passed === false)
            ? "unmet"
            : "insufficient_data",
    };
  }
  function health(p) {
    if (p.blocked.length)
      return "重复轮或请求数据不完整。仅保留观测，先补齐计时。";
    if (p.pressure > 0 && p.samples > 0)
      return (
        "高 KV 且排队 " +
        p.pressure +
        " / " +
        p.samples +
        " 个采样点。保留为业务对照，先补低并发或等 KV 容量对照，再判断计算扩展。"
      );
    if (!p.runs.every((r) => r.samples > 0 && r.pressure === 0))
      return "部分轮次缺少有效 KV 采样，无法排除容量限制。";
    return "已采样时段未见高 KV 与排队同时出现。执行校准仍需核对实际批量、上下文和内核路径。";
  }
  function compare(group, idA, idB) {
    const a = group.instances?.get(idA),
      b = group.instances?.get(idB);
    if (!a || !b || a.id === b.id)
      return { reason: "请在当前负载中选择两次不同的实测运行。" };
    if (a.tp === b.tp)
      return { reason: "同一配置的重复轮可查看波动，不计为部署收益。" };
    if (a.blocked.length || b.blocked.length)
      return { reason: "缺少完整的重复轮或请求数据，暂停等服务成本比较。" };
    if (a.passed == null || b.passed == null)
      return { reason: "需要服务目标和每轮的达标数据。" };
    if (!a.passed || !b.passed)
      return {
        reason:
          "至少一个配置未能每轮达标。可比较实测结果，暂不换算同等服务成本。",
      };
    if (
      ![a, b].every((p) => finite(p.goodput_per_gpu) && p.goodput_per_gpu > 0)
    )
      return { reason: "无有效吞吐数据。" };
    const unit = (r) => (1e6 * r.gpuHours) / r.hits;
    return {
      hours: unit(a) - unit(b),
      unitChange: unit(b) / unit(a) - 1,
      instanceChange:
        (b.tp * b.goodput_per_gpu) / (a.tp * a.goodput_per_gpu) - 1,
    };
  }
  function cost(group, idA, idB, v) {
    const diff = compare(group, idA, idB);
    if (diff.reason) return diff;
    const n = (k) => (nonnegative(v[k]) ? v[k] : NaN);
    const volume =
      Number.isSafeInteger(v.volume) && v.volume > 0 ? v.volume : NaN;
    const hours = (diff.hours * volume) / 1e6;
    let saving = NaN;
    if (v.billing === "gpu") saving = hours * n("rate");
    if (v.billing === "node")
      saving = (n("rentA") - n("rentB")) * n("rentPrice");
    if (v.billing === "own" && n("pue") >= 1)
      saving = (n("kwhA") - n("kwhB")) * n("pue") * n("tariff");
    const net = finite(volume) ? saving + n("otherA") - n("otherB") : NaN,
      invest = n("invest");
    return {
      ...diff,
      hours,
      net,
      annual: 12 * net - invest,
      roi: invest > 0 ? (12 * net - invest) / invest : NaN,
      months: invest > 0 && net > 0 ? invest / net : NaN,
      allocated: v.billing === "own" ? net + n("fixedA") - n("fixedB") : NaN,
    };
  }
  return { validate, validGoal, editable, evaluate, health, compare, cost };
})();
if (typeof module !== "undefined") module.exports = scalingDecision;
