import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { setImmediate as tick } from "node:timers/promises";

// Count DOM replacements, independent of timing / host load.
async function launcher(
  clock = { setTimeout, clearTimeout },
  tab = new Map(),
  autoConnect = true,
  head = "local",
) {
  const events = {};
  const elements = new Map(),
    requests = [];
  const el = (id) => {
    if (!elements.has(id))
      elements.set(id, {
        value: "",
        dataset: {},
        style: { setProperty() {} },
        children: [],
        writes: 0,
        set innerHTML(v) {
          this.html = v;
          this.writes++;
        },
        get innerHTML() {
          return this.html;
        },
        querySelector: el,
        querySelectorAll: () => [],
        getContext: () => ({}),
        classList: { toggle() {}, add() {}, remove() {} },
        setAttribute() {},
        removeAttribute() {},
        append() {},
        replaceChildren(...children) {
          this.children = children;
        },
        insertAdjacentHTML() {},
        addEventListener() {},
      });
    return elements.get(id);
  };
  const document = Object.assign(el("document"), {
    body: el("body"),
    getElementById: el,
    createElement: el,
  });
  const matchMedia = () => ({ matches: false, addEventListener() {} });
  const config = {
    model_cfg: { model_path: "/models", model_name: "M802" },
    container_cfg: {
      devices: ["/dev/dri/renderD128"],
      image_name: "vllm",
      image_tag: "latest",
    },
    vllm_deploy_cfg: {
      "--host": "localhost",
      "--port": 8000,
      "--max-model-len": 4096,
    },
    vllm_bench_cfg: {
      "--host": "localhost",
      "--port": 8000,
      "--dataset-name": "random",
      "--random-input-len": 256,
      "--random-output-len": 128,
      "--max-concurrency": 4,
      "--num-prompts": 16,
    },
    profiler_cfg: { enable: false },
    run_name: "test",
  };
  const fetch = async (url, params) => {
    requests.push(url);
    const body = params.body && JSON.parse(params.body);
    const data = {
      "/api/config": { config },
      "/api/fabric": { head, roots: ["/models"] },
      "/api/run/status": { running: false },
      "/api/fabric/discover":
        body?.kind === "gpu"
          ? [
              {
                gpus: [
                  {
                    path: "/dev/dri/renderD128",
                    accessible: true,
                    total: 2 ** 35,
                    used: 0,
                  },
                ],
              },
            ]
          : [
              {
                models: Array.from({ length: 803 }, (_, i) => ({
                  name: "M" + i,
                })),
              },
            ],
    }[url];
    assert.ok(data, url);
    return { ok: true, json: async () => data };
  };
  const script = readFileSync(
    new URL("../../public/launch.js", import.meta.url),
    "utf8",
  );
  runInNewContext(script, {
    document,
    location: {
      search: "",
      port: "18998",
      assign(url) {
        events.destination = url;
      },
    },
    URLSearchParams,
    fetch,
    matchMedia,
    window: { matchMedia, addEventListener: (type, fn) => (events[type] = fn) },
    sessionStorage: {
      getItem: (key) => tab.get(key) ?? null,
      setItem: (key, value) => tab.set(key, value),
      removeItem: (key) => tab.delete(key),
    },
    ResizeObserver: class {
      observe() {}
    },
    requestAnimationFrame: () => 1,
    ...clock,
    console: {
      error(e) {
        throw e;
      },
    },
  });
  await tick();
  if (!autoConnect) return { el, requests, events };
  await el("connect").onclick();
  await tick();
  assert.match(el("model").innerHTML, /M802/);
  assert.equal(el("prepare").disabled, false);
  return { el, requests, events };
}

test("benchmark typing keeps discovery DOM stable and coalesces plan and undo", async () => {
  const { el, requests } = await launcher();
  const count = requests.length;
  const edits = { cc: "256", prompts: "512", input: "1024", output: "256" };
  const writes = () =>
    ["model", "gpus", "tp", "pp", "dp"].map((id) => el(id).writes);
  const initial = writes();
  for (const [id, value] of Object.entries(edits)) {
    const steps = el("steps").writes;
    for (let n = 0; n <= value.length; n++) {
      el(id).value = value.slice(0, n);
      el(id).oninput();
      assert.equal(el("prepare").disabled, n === 0);
    }
    assert.equal(el("steps").writes, steps);
    el(id).onblur();
    assert.equal(el("steps").writes, steps + 1);
  }
  assert.match(el("checks").innerHTML, /1280 \/ 4096/);
  assert.equal(requests.length, count);
  assert.deepEqual(writes(), initial);
  el("undo").onclick();
  assert.equal(el("output").value, 128);
  assert.equal(el("model").writes, initial[0]);
  el("filter").value = "M799";
  el("filter").oninput();
  assert.match(el("model").innerHTML, /M799/);
  assert.doesNotMatch(el("model").innerHTML, /M798/);
});

test("idle validation updates, and undo cancels a pending edit", async () => {
  let pending = null;
  const { el } = await launcher({
    setTimeout(fn, ms) {
      assert.equal(ms, 150);
      pending = fn;
      return fn;
    },
    clearTimeout(fn) {
      if (fn === pending) pending = null;
    },
  });
  el("input").value = "4096";
  el("input").oninput();
  assert.equal(el("prepare").disabled, true);
  pending();
  assert.match(el("checks").innerHTML, /超过最大上下文/);
  el("input").value = "512";
  el("input").oninput();
  assert.equal(el("prepare").disabled, false);
  el("undo").onclick();
  assert.equal(pending, null);
  assert.equal(el("input").value, 256);
  assert.match(el("checks").innerHTML, /384 \/ 4096/);
});

test("returning to the launcher restores the tab draft without probing again", async () => {
  const tab = new Map();
  const first = await launcher(undefined, tab);
  first.el("parameterTab").onclick();
  first.el("cc").value = "256";
  first.el("cc").oninput();
  first.el("cc").onblur();
  first.el("parameterPanel").scrollTop = 130;
  first.events.pagehide();
  const second = await launcher(undefined, tab, false);
  assert.equal(second.el("cc").value, 256);
  assert.equal(second.el("parameterPanel").hidden, false);
  assert.equal(second.el("parameterPanel").scrollTop, 130);
  assert.equal(
    second.el("connState").textContent,
    first.el("connState").textContent,
  );
  assert.equal(second.el("model").value, "M802");
  assert.equal(second.el("prepare").disabled, false);
  assert.ok(!second.requests.includes("/api/fabric/discover"));
  const other = await launcher(undefined, tab, false, "different-host");
  assert.equal(other.el("cc").value, 4);
  assert.equal(other.el("prepare").disabled, true);
  second.el("reset").onclick();
  second.events.pagehide();
  const reset = await launcher(undefined, tab, false);
  assert.equal(reset.el("cc").value, 4);
  assert.equal(reset.el("prepare").disabled, true);
});
test("switching machines cannot restore an out-of-date snapshot", async () => {
  const tab = new Map();
  const first = await launcher(undefined, tab);
  first.el("manyHosts").onclick();
  first.events.pagehide();
  const second = await launcher(undefined, tab, false);
  assert.equal(second.el("cluster").hidden, false);
  assert.equal(second.el("prepare").disabled, true);
  assert.equal(second.el("connect").disabled, true);
});

test("head edits isolate the running service until a verified switch", async () => {
  const { el, events, requests } = await launcher(
    undefined,
    new Map(),
    true,
    "cse-ai-8",
  );
  const count = requests.length;
  const host = el("host");
  const type = (value) => {
    host.value = value;
    host.oninput();
  };
  type("cse-ai-17 & whoami");
  await el("connect").onclick();
  assert.equal(events.destination, undefined);
  type("cse-ai-17");
  assert.equal(el("headChange").hidden, false);
  assert.equal(el("prepare").disabled, true);
  await el("prepare").onclick();
  el("scan").onclick();
  assert.equal(requests.length, count);
  host.onkeydown({ key: "Escape" });
  assert.equal(host.value, "cse-ai-8");
  assert.equal(el("prepare").disabled, false);
  assert.equal(el("headChange").hidden, true);
  type(" CSE-AI-17.amd.com. ");
  host.onkeydown({ key: "Enter" });
  assert.equal(
    events.destination,
    "http://localhost:18990/?target=cse-ai-17.amd.com",
  );
  assert.equal(requests.length, count);
});
