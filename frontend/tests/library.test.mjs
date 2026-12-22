import { test } from "node:test";
import assert from "node:assert/strict";
import {
  parseCatalog,
  visibleRuns,
  measurementRequest,
  reconcile,
  uploadTrace,
  request,
} from "../src/api.ts";
const trace = {
  run_dir: "r1",
  source: "VAP",
  updated: 100,
  rank_traces: 2,
  timed: false,
  model: "Tiny",
  parallel: "TP2",
};
const timing = { ...trace, run_dir: "r2", timed: true, rank_traces: 0 };
const runs = [trace, timing];
test("missing fields never make an ineligible timing selectable", () => {
  assert.deepEqual(parseCatalog({ reports: ["a.json"], runs }).runs, runs);
  assert.throws(() =>
    parseCatalog({ reports: [], runs: [{ ...trace, timed: "false" }] }),
  );
});
test("search is case insensitive and combines with type", () => {
  assert.deepEqual(visibleRuns(runs, "trace", " tiny "), [trace]);
  assert.deepEqual(visibleRuns(runs, "all", "R2"), [timing]);
  assert.deepEqual(visibleRuns(runs, "timed", "tp2"), [timing]);
});
test("refresh keeps only still valid timing selections and preserves repeat IDs", () => {
  const before = new Map([
    ["r1", "p0"],
    ["r2", " p1 "],
    ["deleted", "p2"],
  ]);
  const next = reconcile(before, runs);
  assert.equal(before.size, 3);
  assert.deepEqual(measurementRequest(" x ", next), {
    hardware: "x",
    runs: [{ run: "r2", repeat: "p1" }],
  });
  assert.throws(() => measurementRequest("", next));
  assert.throws(() => measurementRequest("x", new Map([["r1", "  "]])));
});
test("import posts binary content and encoded metadata", async (t) => {
  const file = new File(["{}"], "rank 1&2.json");
  t.mock.method(globalThis, "fetch", async (path, opts) => {
    assert.equal(
      new URL(path, "http://localhost").searchParams.get("name"),
      file.name,
    );
    assert.equal(opts.body, file);
    assert.equal(opts.headers["Content-Type"], "application/octet-stream");
    return Response.json({ run: "r1" });
  });
  assert.equal(
    await uploadTrace(file, "12", new AbortController().signal),
    "r1",
  );
});
test("a stale session produces a clear error instead of JSON parse errors", async (t) => {
  t.mock.method(
    globalThis,
    "fetch",
    async () => new Response("not signed in", { status: 401 }),
  );
  await assert.rejects(
    request("/api/library", new AbortController().signal),
    /登录已过期/,
  );
});
