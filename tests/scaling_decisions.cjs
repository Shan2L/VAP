// Run with node tests/scaling_decisions.cjs [optional paired report]
const dc = require("../public/decisions.js");
const assert = require("node:assert/strict");
const cfg = (tp, sec) => ({
  tp,
  blocked: [],
  runs: [1, 2].map((repeat) => ({
    repeat,
    id: tp + "-" + repeat,
    seconds: sec,
    latency_pairs_s_ms: [
      [1, 10],
      [2, 20],
      [1, 100],
      [4, 12],
    ],
  })),
});
const goal = { ttft_s: 2, tpot_ms: 20, attainment: 0.5 };
const g = { workload: { requests: 4 }, configurations: [cfg(1, 4), cfg(2, 1)] };
dc.validate(g);
assert(dc.editable(g));
const x = dc.evaluate(g, goal);
assert.equal(x.min_tp, 1);
assert.equal(x.best_tp, 2);
const [a, b] = x.configurations;
assert.equal(a.worst, 0.5);
assert.equal(a.runs[0].hits, 2);
assert.equal(a.goodput_per_gpu, 0.5);
assert.equal(g.configurations[0].passed, undefined);
const runA = a.runs[0].id,
  runB = b.runs[0].id;
assert(dc.compare(x, runA, runA).reason);
assert(dc.compare(x, runA, "unknown").reason);
assert(dc.compare(x, a, b).reason);
assert(dc.compare(x, runA, a.runs[1].id).reason);
assert(dc.compare(x, runA, runB).hours > 0);
assert.equal(dc.compare(x, runB, runA).hours, -dc.compare(x, runA, runB).hours);
const different = structuredClone(g);
different.configurations[0].runs[1].seconds = 16;
different.configurations[0].runs[0].goodput_per_gpu = 999;
const varied = dc.evaluate(different, goal);
assert.equal(dc.compare(varied, runA, runB).unitChange, -0.5);
assert.equal(dc.compare(varied, a.runs[1].id, runB).unitChange, -0.875);
assert.equal(varied.instances.get(runA).gpuHours, 4 / 3600);
for (const invalid of [
  { role: "predicted" },
  { role: "trace" },
  { id: runB },
  { id: "" },
]) {
  const bad = structuredClone(g);
  Object.assign(bad.configurations[0].runs[0], invalid);
  assert(dc.compare(dc.evaluate(bad, goal), runA, runB).reason);
}
assert.equal(dc.compare(x, runA, runB).unitChange, -0.5);
assert.equal(
  dc.evaluate({ ...g, configurations: [cfg(1, 1)] }, goal).min_tp,
  1,
);
const c = {
  volume: 3600,
  otherA: 0,
  otherB: 0,
  billing: "gpu",
  rate: 2,
  invest: 12,
};
const priced = dc.cost(x, runA, runB, c);
assert(Math.abs(priced.net - 2) < 1e-9);
assert(Math.abs(priced.roi - 1) < 1e-9);
assert(Number.isNaN(dc.cost(x, runA, runB, { ...c, invest: 0 }).roi));
assert(Number.isNaN(dc.cost(x, runA, runB, { ...c, rate: null }).net));
assert.equal(
  dc.cost(x, runA, runB, {
    ...c,
    billing: "node",
    rentA: 720,
    rentB: 720,
    rentPrice: 5,
  }).net,
  0,
);
const own = dc.cost(x, runA, runB, {
  ...c,
  billing: "own",
  kwhA: 3600,
  kwhB: 3000,
  tariff: 0.6,
  pue: 1.2,
  fixedA: 7000,
  fixedB: 6000,
});
assert.equal(own.net, 432);
assert.equal(own.allocated, 1432);

assert.equal(dc.evaluate(g, { ...goal, attainment: 0.6 }).status, "unmet");
assert.throws(() => dc.evaluate(g, { ...goal, attainment: 1.01 }));
g.configurations[0].runs[1].latency_pairs_s_ms[1] = [99, 0];
assert.equal(dc.evaluate(g, goal).min_tp, 2);
assert(dc.cost(dc.evaluate(g, goal), runA, runB, c).reason);
const legacy = JSON.parse(JSON.stringify(x));
for (const p of legacy.configurations)
  for (const r of p.runs) delete r.latency_pairs_s_ms;
assert(!dc.editable(legacy));
assert.equal(dc.evaluate(legacy, goal).min_tp, 1);
assert.equal(dc.cost(dc.evaluate(legacy, goal), runA, runB, c).net, priced.net);
for (const invalid of [
  { seconds: 0 },
  { hits: null },
  { hits: 5 },
  { hits: 3 },
  { hits: 2.5 },
]) {
  const bad = structuredClone(legacy);
  Object.assign(bad.configurations[0].runs[0], invalid);
  assert(dc.cost(dc.evaluate(bad, goal), runA, runB, c).reason);
}
g.configurations[0].runs.pop();
assert(dc.evaluate(g, goal).configurations[0].blocked.length);
g.configurations[0].runs[0].latency_pairs_s_ms.pop();
assert.throws(() => dc.validate(g));
if (process.argv[2]) {
  const db = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8"));
  let requests = 0;
  for (const group of db.groups) {
    dc.validate(group);
    assert(dc.editable(group));
    const out = dc.evaluate(group, db.goal);
    assert.equal(out.min_tp, group.min_tp);
    assert.equal(
      out.instances.size,
      group.configurations.reduce((n, p) => n + p.runs.length, 0),
    );
    out.configurations.forEach((p, i) => {
      const expected = group.configurations[i];
      assert.equal(p.passed, expected.passed);
      p.runs.forEach((r, j) => {
        assert.equal(r.hits, expected.runs[j].hits);
        requests += r.latency_pairs_s_ms.length;
      });
    });
  }
  assert.equal(requests, db.requests);
  console.log(
    "Reconciled",
    requests,
    "requests across",
    db.groups.length,
    "workloads.",
  );
}
console.log("Passed scaling decisions.");
