const assert = require("node:assert/strict");
const { scaling, catalog, calibrate } = require("../public/kernel-gap.js");
const header = (gpus) => ({ run: "tp" + gpus, gpus, topology: { tp: gpus } });
const phase = { sequences_per_step: { a: 4, b: 4 }, pillars: { ideal: {} } };
const pair = {
  comparison: {
    a: header(1),
    b: header(2),
    mode: "scaling",
    phases: { decode: phase },
  },
  comparison_issues: [],
};
const m = scaling(pair, "decode");
assert.equal(m.factor, 0.5);
for (const update of [
  { single: true },
  { comparison_issues: ["mismatch"] },
  { comparison: { ...pair.comparison, b: header(1) } },
  {
    comparison: {
      ...pair.comparison,
      b: { gpus: 2, topology: { tp: 2, ep: 2 } },
    },
  },
]) {
  assert(scaling({ ...pair, ...update }, "decode").reason);
}
phase.sequences_per_step.b = 3;
assert(scaling(pair, "decode").reason);
const edge = (rank, t, stream = 1) => ({
  rank,
  stream,
  src: 0,
  dst: 1,
  events: [
    [5, 0, "gemm", t, 0],
    [8, 0, "gemm", 3 * t, 1],
    [9, 1, "other", 11, 1],
    [10, 2, "comm", 2, 0],
  ],
});
const graph = (...edges) => ({ names: ["mm", "fill", "comm"], edges });
const a = catalog(graph(edge(0, 16)));
const b = catalog(graph(edge(0, 9), edge(1, 11)));
calibrate(b, a, m);
assert.equal(b.list.length, 3);
assert.equal(b.list[0].spread, 2);
assert.equal(b.list[0].ideal, 8);
assert.equal(b.locations.get("1/1").ideal, 24);
assert.equal(b.list[2].ideal, null);
const wrong = edge(1, 8);
wrong.events.shift();
const mismatch = catalog(graph(edge(0, 9), wrong));
calibrate(mismatch, a, m);
assert(mismatch.list.every((r) => r.ideal === null));
assert.equal(mismatch.list[0].items.length, 1);
const multi = catalog(graph(edge(0, 9), edge(0, 10, 2), edge(1, 11)));
calibrate(multi, a, m);
assert(multi.list.every((r) => r.items.length === 1 && r.ideal === null));
calibrate(b, a, {});
assert(b.list.every((r) => r.ideal === null));
assert.equal(catalog(null).list.length, 0);
console.log("Passed representative kernel matching and TP calibration.");

const { ringTime, collectives, summarize } = require("../public/kernel-gap.js");
calibrate(b, a, m, new Set([b.list[2].signature]));
assert.equal(b.list[2].ideal, 11);
assert.equal(b.list[0].ideal, 8);
calibrate(b, a, m, new Set([b.list[0].signature]));
assert.equal(b.list[0].ideal, 16);
assert.equal(b.list[2].ideal, null);
assert.deepEqual(summarize([b.list[0], b.list[2]], 2), {
  actual: 21,
  matched: 10,
  covered: 1,
  ideal: 16,
  gap: -6,
});
assert.equal(summarize([b.list[2]], 2).gap, null);
const params = { bytes: 40000, alpha: 1, gbps: 10 };
assert.equal(ringTime("all_reduce", 4, params), 12);
for (const op of ["all_gather", "reduce_scatter"])
  assert.equal(ringTime(op, 4, params), 6);
for (const bad of [
  null,
  { ...params, alpha: -1 },
  { ...params, gbps: 0 },
  { ...params, bytes: 0 },
])
  assert.equal(ringTime("all_reduce", 4, bad), null);
assert.equal(ringTime("all_to_all", 4, params), null);
const cg = {
  nodes: [{}, { op: "all_reduce", ordinal: 2, incoming: [0, 1] }],
  edges: [
    { rank: 0, comm: 17, duration: 14 },
    { rank: 1, comm: 19, duration: 22 },
  ],
};
const csr = collectives(cg, new Map([[1, params]]));
assert.equal(csr[0].spread, 8);
assert.equal(summarize(csr, 2).gap, 12);
assert.equal(collectives(cg, new Map())[0].ideal, null);
console.log("Passed fixed-cost grouping, matched coverage and Ring estimates.");
