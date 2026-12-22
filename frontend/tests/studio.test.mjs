import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

// Exercise the exact browser calculations with a small, isolated page fixture.
function fixture() {
  const el = new Map();
  const getElementById = (id) => {
    if (!el.has(id))
      el.set(id, {
        value: "",
        dataset: {},
        classList: { toggle() {} },
        get valueAsNumber() {
          return this.value === "" ? NaN : Number(this.value);
        },
        replaceChildren(...opts) {
          this.value = opts[0]?.value ?? "";
        },
      });
    return el.get(id);
  };
  const document = {
    getElementById,
    querySelectorAll: () => [],
    addEventListener() {},
  };
  const read = (file) =>
    readFileSync(new URL("../../" + file, import.meta.url), "utf8");
  return runInNewContext(
    read("public/decisions.js") +
      "\n" +
      read("windows/studio.js") +
      "\n;({front,project,accept,mode,draw,savings,get: $,set: (k,v)=>$(k).value=v})",
    {
      document,
      location: { search: "" },
      URLSearchParams,
      window: { scrollTo() {} },
      Option: class {
        constructor(text, value) {
          this.value = value;
        }
      },
    },
  );
}
test("frontier is independent of input order and ignores dominated points", () => {
  const { front, project } = fixture();
  const base = { tp: 1, x: 1, y: 90 };
  const pts = project(base, [1, 2, 4], 0.2, 0.4);
  assert.ok(Math.abs(pts[1].y - 75) < 1e-8);
  assert.equal(pts[1].x, 0.7);
  assert.deepEqual(
    Array.from(front([...pts, { tp: 8, x: 1, y: 10 }]), (p) => p.tp),
    [4, 2, 1],
  );
});
test("what-if controls do not change observed ROI, new SLO can block it", () => {
  const { accept, mode, draw, savings, get, set } = fixture();
  const goal = { ttft_s: 2, tpot_ms: 40, attainment: 1 };
  const configurations = [1, 2].map((tp) => ({
    tp,
    output_tps: 100 * tp,
    per_gpu: 100,
    ttft_p95_s: 1 / tp,
    blocked: [],
    runs: [1, 2].map((repeat) => ({
      id: "t" + tp + "r" + repeat,
      repeat,
      seconds: 3 / tp,
      latency_pairs_s_ms: [[1 / tp, 20]],
    })),
  }));
  accept(
    {
      schema_version: 1,
      goal,
      groups: [{ workload: { requests: 1 }, configurations }],
    },
    "test",
  );
  set("a", "t1r1");
  set("b", "t2r2");
  get("results").onclick({
    target: { closest: () => ({ dataset: { tp: "2" } }) },
  });
  assert.match(get("inspect").innerHTML, /基线 TP1/);
  assert.equal(savings().hours, 0);
  mode(true);
  set("fixed", 80);
  draw();
  assert.equal(savings().hours, 0);
  set("gfirst", 0.6);
  get("limits").oninput();
  assert.match(savings().reason, /暂不换算同等服务成本/);
});
