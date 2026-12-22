// Run with Node. The same implementation powers the workspace slider.
const assert = require("node:assert/strict");
const {
  replay,
  propagation,
  correspondingSlot,
} = require("../public/critical.js");
const edge = (rank, src, dst, cost, wait, label = 0) => ({
  src,
  dst,
  cost,
  rank,
  wait,
  events: [[10 + rank, label, "other", cost, 0]],
});
const graph = {
  names: ["slow", "other"],
  order: [0, 1, 2, 3],
  edges: [
    edge(0, 0, 1, 44, 0),
    edge(1, 0, 1, 6, 38),
    edge(0, 1, 2, 8, 0),
    edge(1, 1, 2, 8, 0),
    edge(1, 2, 3, 1, 0, 1),
    edge(2, 0, 3, 39, 21, 1),
  ],
  nodes: [
    { incoming: [], finish: 0, transfer: 0 },
    { incoming: [0, 1], finish: 49, transfer: 5 },
    { incoming: [2, 3], finish: 59, transfer: 2 },
    { incoming: [4, 5], finish: 60, transfer: 0 },
  ],
};
const trial = (i, fraction, scope = "one") =>
  replay(graph, i, graph.edges[i].events[0], fraction, scope);
assert.deepEqual(trial(0, 0).finish, [0, 49, 59, 60]);
assert.deepEqual(trial(1, 1).finish, [0, 49, 59, 60]);
assert.deepEqual(trial(0, 1).finish, [0, 11, 21, 39]);
const flow = propagation(graph, 1, trial(0, 1));
assert.deepEqual(
  flow.map((x) => x.gain),
  [38, 38, 21],
);
assert.deepEqual(
  flow.map((x) => x.ranks),
  [[1], [0, 1], [2]],
);
assert.equal(flow[0].changed, true);
assert.equal(trial(0, 0.5, "rank").calls, 2);
assert.equal(trial(0, 0.5, "all").calls, 4);
assert.deepEqual(trial(0, 0.5, "all").finish, [0, 27, 33, 39]);
for (const scope of ["one", "rank", "all"]) {
  let last = 60;
  for (let i = 0; i <= 100; i++) {
    const time = trial(0, i / 100, scope).finish.at(-1);
    assert(time <= last && time >= 39);
    last = time;
  }
}
const x = graph.edges[0],
  other = graph.edges[1];
const duplicate = { events: [...other.events, ...other.events] };
assert.equal(correspondingSlot(graph, x, 0, graph, other), 0);
assert.equal(correspondingSlot(graph, x, 0, graph, duplicate), null);
assert.equal(correspondingSlot(graph, x, 0, graph, graph.edges[5]), null);
assert.equal(correspondingSlot(graph, duplicate, 1, graph, duplicate), 1);
console.log(
  "Passed replay, limiter changes, downstream absorption, rank/group scopes and event matching.",
);
