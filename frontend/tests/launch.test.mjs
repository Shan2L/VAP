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
  profileConfig = { enable: false },
  fabric = {},
  browser = new Map(),
) {
  const events = {},
    bodies = [];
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
    profiler_cfg: profileConfig,
    run_name: "test",
    host: head,
  };
  const fetch = async (url, params) => {
    requests.push(url);
    const body = params.body && JSON.parse(params.body);
    if (body) bodies.push(body);
    const data = {
      "/api/config": { config },
      "/api/fabric": { machines: ["cse-ai-6", "cse-ai-8"], roots: ["/models"], ...fabric },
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
    machineTestView: { update() {} },
    serverView: { update() {} },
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
    localStorage: {
      getItem: (key) => browser.get(key) ?? null,
      setItem: (key, value) => browser.set(key, value),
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
  if (!autoConnect) return { el, requests, events, bodies };
  await el("connect").onclick();
  await tick();
  assert.match(el("model").innerHTML, /M802/);
  assert.equal(el("prepare").disabled, false);
  return { el, requests, events, bodies };
}

test("benchmark typing keeps discovery DOM stable and coalesces plan and undo", async () => {
  const { el, requests } = await launcher();
  const count = requests.length;
  const edits = { cc: "256", prompts: "512", input: "1024", output: "256" };
  const writes = () =>
    ["model", "gpus", "tp", "pp", "dp"].map((id) => el(id).writes);
  const initial = writes();
  for (const [id, value] of Object.entries(edits)) {
    const steps = el("notice").writes;
    for (let n = 0; n <= value.length; n++) {
      el(id).value = value.slice(0, n);
      el(id).oninput();
      assert.equal(el("prepare").disabled, n === 0);
    }
    assert.equal(el("notice").writes, steps);
    el(id).onblur();
    assert.equal(el("notice").writes, steps + 1);
  }
  assert.equal(el("notice").innerHTML, "");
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
  assert.match(el("notice").innerHTML, /超过最大上下文/);
  el("input").value = "512";
  el("input").oninput();
  assert.equal(el("prepare").disabled, false);
  el("undo").onclick();
  assert.equal(pending, null);
  assert.equal(el("input").value, 256);
  assert.equal(el("notice").innerHTML, "");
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
test("a machine chosen on the page stays connected across pages and tabs", async () => {
  const tab = new Map(),
    browser = new Map();
  // The configuration on disk names no machine.
  const open = (session, clock) =>
    launcher(clock, session, false, "", undefined, undefined, browser);
  const first = await open(tab);
  assert.ok(!first.requests.includes("/api/fabric/discover"));
  first.el("host").value = "cse-ai-8";
  await first.el("connect").onclick();
  await tick();
  first.events.pagehide();
  const back = await open(tab);
  assert.equal(back.el("host").value, "cse-ai-8");
  assert.equal(back.el("inventory").hidden, false);
  assert.ok(!back.requests.includes("/api/fabric/discover"));

  const draft = JSON.parse(tab.get("vap.launch.v1"));
  draft.detected.stamp -= 120000;
  const late = await open(new Map([["vap.launch.v1", JSON.stringify(draft)]]));
  assert.equal(late.el("inventory").hidden, false);
  assert.equal(late.bodies.filter((b) => b.kind === "gpu").length, 1);

  const other = await open(new Map());
  await tick();
  assert.equal(other.el("host").value, "cse-ai-8");
  assert.equal(other.el("inventory").hidden, false);
});

test("a stale cluster or clock probe draft cannot restore a connected snapshot", async () => {
  for (const field of ["distributed_cfg", "clock_probe_cfg"]) {
    const tab = new Map();
    const first = await launcher(undefined, tab);
    assert.equal(first.el("manyHosts").hidden, true);
    assert.equal(first.el("manyHosts").disabled, true);
    first.events.pagehide();
    const draft = JSON.parse(tab.get("vap.launch.v1"));
    const cfg = draft.plan.config;
    if (field === "distributed_cfg") cfg.distributed_cfg.enable = true;
    else cfg.clock_probe_cfg.enabled = true;
    tab.set("vap.launch.v1", JSON.stringify(draft));
    const second = await launcher(undefined, tab, false);
    assert.equal(second.el("prepare").disabled, true);
    assert.equal(second.el("manyHosts").hidden, true);
    assert.ok(!second.requests.includes("/api/fabric/discover"));
  }
});

test("another machine is used on this page only after connecting to it", async () => {
  const { el, bodies, requests } = await launcher(undefined, new Map(), true, "cse-ai-8");
  const count = requests.length;
  const host = el("host");
  const type = (value) => {
    host.value = value;
    host.oninput();
  };
  type("cse-ai-17 & whoami");
  await el("connect").onclick();
  type("cse-ai-17");
  assert.equal(el("headChange").hidden, false);
  // The connected machine stays on the page until the other one answers.
  assert.equal(el("idle").hidden, true);
  assert.equal(el("inventory").hidden, false);
  assert.match(el("hostInfo").textContent, /仍连着 cse-ai-8/);
  assert.equal(el("prepare").disabled, true);
  await el("prepare").onclick();
  el("scan").onclick();
  assert.equal(requests.length, count);
  host.onkeydown({ key: "Escape" });
  assert.equal(host.value, "cse-ai-8");
  assert.equal(el("prepare").disabled, false);
  assert.equal(el("headChange").hidden, true);
  type("");
  assert.equal(el("headChange").hidden, true);
  assert.equal(el("inventory").hidden, false);
  host.onblur();
  assert.equal(host.value, "cse-ai-8");
  type(" CSE-AI-17.amd.com. ");
  await el("connect").onclick();
  await tick();
  assert.equal(host.value, "cse-ai-17");
  assert.deepEqual(bodies.at(-1).nodes, ["cse-ai-17"]);
  assert.equal(el("mode").textContent, "cse-ai-17");
  assert.equal(el("prepare").disabled, false);
  // The first undo only takes back the automatic GPU selection.
  el("undo").onclick();
  el("undo").onclick();
  assert.equal(host.value, "cse-ai-8");
  assert.equal(el("prepare").disabled, true);
});

test("nothing is probed or enabled before a machine is chosen", async () => {
  const { el, requests } = await launcher(undefined, new Map(), false, "");
  assert.equal(el("host").value, "");
  assert.match(el("headOptions").innerHTML, /cse-ai-8/);
  assert.equal(el("prepare").disabled, true);
  assert.equal(el("parameterTab").disabled, true);
  await el("connect").onclick();
  assert.ok(!requests.includes("/api/fabric/discover"));
  el("host").value = "cse-ai-8";
  el("host").oninput();
  assert.equal(el("connect").textContent, "预连接并检测");
  assert.equal(el("headChange").hidden, true);
  assert.equal(el("idle").hidden, false);
  await el("connect").onclick();
  await tick();
  assert.equal(el("parameterTab").disabled, false);
  assert.equal(el("prepare").disabled, false);
});

test("capture targets preserve manual windows and keep the timed load intact", async () => {
  const tab = new Map();
  const { el, events } = await launcher(undefined, tab);
  el("drawer").showModal = el("drawer").close = () => {};
  for (const id of ["delay", "iters", "samples", "mixedRate"])
    el(id).checkValidity = () => true;
  el("capture").onclick();
  function select(mode) {
    el("captureMode").value = mode;
    el("captureMode").onchange();
  }
  el("delay").value = "8";
  el("iters").value = "30";
  select("full");
  assert.equal(el("iters").disabled, true);
  assert.equal(+el("iters").value, 0);
  select("manual");
  assert.equal(el("delay").value, "8");
  select("decode");
  assert.ok(+el("delay").value > 0);
  select("mixed");
  assert.equal(el("rateField").hidden, false);
  select("prefill");
  assert.equal(el("rateField").hidden, true);
  assert.equal(el("delay").disabled, true);
  assert.equal(+el("delay").value, 0);
  el("save").onclick();
  assert.match(el("capture").textContent, /Prefill/);
  events.pagehide();
  const { config } = JSON.parse(tab.get("vap.launch.v1")).plan;
  assert.equal(config.profiler_cfg.capture_mode, "prefill");
  assert.equal(config.profiler_cfg.enable, true);
  assert.equal(config.vllm_bench_cfg["--random-output-len"], 128);
  assert.equal(config.vllm_bench_cfg["--request-rate"], undefined);
});

test("legacy profile defaults match the server and explicit false is respected", async () => {
  const { el } = await launcher(undefined, new Map(), true, "local", { profiler: "torch" });
  assert.match(el("capture").textContent, /手动/);
  const disabled = await launcher();
  assert.match(disabled.el("profSub").textContent, /仅运行基准计时/);
});
