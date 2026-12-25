const assert = require("node:assert/strict");
const { shortName, select, longestGaps } = require("../public/breakdown.js");
const { pack, totals, tickStep } = require("../public/trace-lanes.js");

assert.equal(shortName("Cijk_Ailk_BBS_BH_MT64x128x64_SN"), "MT64x128x64");
assert.equal(shortName("void vllm::ops::rms_norm<float>(int)"), "rms_norm");
assert.equal(shortName("triton_poi.kd"), "triton_poi.kd");

const rows = [
  { name: "a_mm", kind: "gemm", us: 10, calls: 10 },
  { name: "B_norm", kind: "other", us: 8, calls: 1 },
  { name: "c_mm", kind: "gemm", us: 9, calls: 3 },
];
const names = (...args) => select(rows, ...args).map((r) => r.name);
assert.deepEqual(names(null, "", "us"), ["a_mm", "c_mm", "B_norm"]);
assert.deepEqual(names(null, "", "each"), ["B_norm", "c_mm", "a_mm"]);
assert.deepEqual(names("gemm", "", "calls"), ["a_mm", "c_mm"]);
assert.deepEqual(names(null, " b_NORM ", "us"), ["B_norm"]);

const ranks = [
  { rank: 0, spans: [[0, 5, "idle"], [5, 9, "compute"], [9, 10, "idle"]] },
  { rank: 1, spans: [[0, 8, "idle"]] },
];
assert.deepEqual(
  longestGaps(ranks, "idle", 2).map((g) => [g.rank, g.low, g.high]),
  [[1, 0, 8], [0, 0, 5]],
);

const events = [
  [1, 0, "10", 0, 10],
  [2, 1, "10", 4, 3],
  [3, 0, "10", 10, 5],
  [4, 1, "2", 1, 2],
];
const lanes = pack(events);
assert.deepEqual(
  lanes.map((l) => [l.stream, l.first, l.events.map((e) => e[0])]),
  [["2", true, [4]], ["10", true, [1, 3]], ["10", false, [2]]],
);
assert.equal(pack(events, 1).flatMap((l) => l.events).length, events.length);
assert.deepEqual(totals(events, 5, 12), [[0, 2, 7], [1, 1, 2]]);
assert.deepEqual(totals(events, 20, 30), []);
assert.equal(tickStep(1000, 5), 200);
assert.equal(tickStep(7, 5), 2);
console.log("Passed single-run breakdown and trace lane checks.");
