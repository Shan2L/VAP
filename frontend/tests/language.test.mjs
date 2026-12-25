import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import { forPeople, pages, split } from "../texts.mjs";

const PUBLIC = new URL("../../public/", import.meta.url);
const read = (name) => readFileSync(new URL(name, PUBLIC), "utf8");
const english = (() => {
  const window = {};
  vm.runInNewContext(read("english.js"), { window });
  return window.vapEnglish;
})();
// Expressions the code searches for, not texts it shows.
const NOT_SHOWN = new Set(["实验失败：(.+)", "显存用完了。没有发现其他程序占用|before becoming ready：(ValueError|.*ValidationError)"]);

test("every text has its English", () => {
  const all = pages(fileURLToPath(PUBLIC));
  const python = process.env.PYTHON || (process.platform === "win32" ? "python" : "python3");
  const root = new URL("../../", import.meta.url);
  const server = JSON.parse(
    execFileSync(python, ["frontend/server_texts.py", "vap"], { cwd: root, encoding: "utf8", env: { ...process.env, PYTHONUTF8: "1" } }),
  );
  for (const [file, texts] of Object.entries(server)) for (const text of texts) for (const one of split(text)) all.set(one, file);
  const missing = [...all].filter(([text]) => forPeople(text) && !NOT_SHOWN.has(text) && !(text in english));
  assert.deepEqual(missing.map(([text, file]) => `${file}: ${text}`), []);
});

test("translations keep every value and no Chinese", () => {
  const holes = (text) => [...new Set(text.match(/\{\d\}/g))].sort().join("");
  for (const [from, to] of Object.entries(english)) {
    assert.equal(holes(to), holes(from), from);
    assert.doesNotMatch(to, /[\u4e00-\u9fff]/, from);
  }
});

// language.js with just enough of a browser to translate.
function translator() {
  class Node {}
  Node.prototype.attachShadow = () => ({});
  class Canvas {
    fillText() {}
    measureText() {}
  }
  const document = { addEventListener() {}, write() {}, documentElement: {}, createTreeWalker: () => ({ nextNode: () => null }), nodeType: 9 };
  const window = { vapEnglish: english, addEventListener() {}, alert() {}, confirm() {}, prompt() {} };
  vm.runInNewContext(read("language.js"), {
    window,
    document,
    localStorage: { getItem: () => "en" },
    Element: Node,
    CanvasRenderingContext2D: Canvas,
    MutationObserver: class {
      observe() {}
    },
  });
  window.vapLanguage.start();
  return window.vapLanguage.text;
}

test("texts put together while a page runs", () => {
  const text = translator();
  for (const [from, to] of [
    ["3 条，共 1 次", "3 rows, 1 run"],
    ["继续跑剩下的 3 次", "Run the remaining 3"],
    ["没达到目标，25% 的请求首 Token 太慢，前沿", "Misses the goal, first token too slow for 25% of requests, Frontier"],
    ["TP1 c4 · 达标 88%", "TP1 c4 · 88% within goal"],
    ["renderD131 链路降级：16 GT/s x8", "renderD131 Degraded link: 16 GT/s x8"],
    // Names people chose stay.
    ["第 2 条：我的配置", "Row 2: 我的配置"],
  ])
    assert.equal(text(from), to);
});
