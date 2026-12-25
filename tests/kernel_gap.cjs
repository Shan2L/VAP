const assert = require("node:assert/strict");
const { catalog, collectives } = require("../public/kernel-gap.js");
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
const b = catalog(graph(edge(0, 9), edge(1, 11)));
assert.equal(b.list.length, 3);
assert.deepEqual([b.list[0].min, b.list[0].max, b.list[0].spread], [9, 11, 2]);
assert.equal(b.locations.get("1/1").spread, 6);
const wrong = edge(1, 8);
wrong.events.shift();
// Another number of calls: nobody knows which ones belong together.
assert.equal(catalog(graph(edge(0, 9), wrong)).list[0].items.length, 1);
const multi = catalog(graph(edge(0, 9), edge(0, 10, 2), edge(1, 11)));
assert(multi.list.every((r) => r.items.length === 1));
assert.equal(catalog(null).list.length, 0);
const cg = {
  nodes: [{}, { op: "all_reduce", ordinal: 2, incoming: [0, 1] }],
  edges: [
    { rank: 0, comm: 17, duration: 14 },
    { rank: 1, comm: 19, duration: 22 },
  ],
};
assert.equal(collectives(cg)[0].spread, 8);
console.log("Passed matching of calls across ranks.");
