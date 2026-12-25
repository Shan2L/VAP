// Every Chinese text of the pages and the server, as templates: "用卡 {0}，测了 {1} 次".
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { parse } from "acorn";

const HAN = /[\u4e00-\u9fff]/;
const SHOWN = /\b(title|aria-label|placeholder|alt|data-tip|aria-valuetext|label)\s*=\s*(?:"([^"]*)"|'([^']*)'|\\"([^"]*)\\")/g;
const ENTITY = { amp: "&", lt: "<", gt: ">", quot: '"', nbsp: "\u00a0", "#39": "'" };

// One text as it stands on the page: spaces collapsed, holes numbered from 0.
export function tidy(text) {
  let n = 0;
  return text
    .replace(/&(amp|lt|gt|quot|nbsp|#39);/g, (_, e) => ENTITY[e])
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\{\}/g, () => `{${n++}}`);
}

// Texts between tags and in attributes people read.
export function split(source) {
  const found = [];
  // Attributes put together before their tag.
  if (/^\s*[\w-]+="/.test(source) && !source.includes("<")) return [...source.matchAll(SHOWN)].map((m) => tidy(m[2] ?? m[3] ?? m[4])).filter((t) => HAN.test(t));
  const body = source.replace(/<!--[\s\S]*?-->/g, "").replace(/<(style|script)\b[\s\S]*?<\/\1>/gi, "");
  // A tag cut off by the end or start of the string still hides its names.
  for (const tag of body.match(/<[a-zA-Z/!][^>]*>?|^[^<>]*"[^<>]*>/g) || [])
    for (const m of tag.matchAll(SHOWN)) found.push(m[2] ?? m[3] ?? m[4]);
  found.push(...body.replace(/<[a-zA-Z/!][^>]*(>|$)/g, "\u0000").replace(/^[^<>\u0000]*"[^<>\u0000]*>/, "").split("\u0000"));
  return found.map(tidy).filter((t) => HAN.test(t));
}

// Joined strings become one template; whatever is not text becomes a hole.
function flat(node) {
  if (node.type === "Literal") return typeof node.value === "string" ? node.value : node.value === null ? "" : String(node.value);
  if (node.type === "TemplateLiteral")
    return node.quasis.map((q, i) => (i ? "{}" : "") + q.value.cooked).join("");
  if (node.type === "BinaryExpression" && node.operator === "+") return flat(node.left) + flat(node.right);
  return "{}";
}

export function fromScript(code) {
  const found = [];
  (function walk(node, inside) {
    if (!node || typeof node.type !== "string") return;
    let joined = inside;
    const text = (node.type === "Literal" && typeof node.value === "string") || node.type === "TemplateLiteral" || (node.type === "BinaryExpression" && node.operator === "+");
    if (text && !inside) {
      const whole = flat(node);
      if (HAN.test(whole)) found.push(...split(whole));
      joined = true;
    } else if (!text) joined = false;
    for (const key in node) {
      const child = node[key];
      if (key === "regex") continue;
      if (Array.isArray(child)) child.forEach((c) => walk(c, joined && c?.type !== "TemplateElement" && isText(c)));
      else if (child && typeof child === "object") walk(child, joined && isText(child));
    }
  })(parse(code, { ecmaVersion: "latest", sourceType: "script", allowReturnOutsideFunction: true }), false);
  return found;
}
const isText = (n) => n && ((n.type === "Literal" && typeof n.value === "string") || n.type === "TemplateLiteral" || (n.type === "BinaryExpression" && n.operator === "+"));

export function fromPage(html) {
  const found = split(html);
  for (const m of html.matchAll(/<script(?![^>]*\bsrc=)(?![^>]*type="(?!text\/javascript|module))[^>]*>([\s\S]*?)<\/script>/gi)) if (HAN.test(m[1])) found.push(...fromScript(m[1]));
  return found;
}

// The language itself, and a bundled library.
const SKIP = new Set(["language.js", "english.js", "scene.js"]);
// Mostly English texts are instructions for the model.
export const forPeople = (text) => (text.match(/[\u4e00-\u9fff]/g) || []).length > 0.05 * text.length;
export function pages(folder) {
  const all = new Map();
  for (const name of readdirSync(folder).sort()) {
    const read = () => readFileSync(join(folder, name), "utf8");
    const texts = name.endsWith(".js") && !SKIP.has(name) ? fromScript(read()) : name.endsWith(".html") ? fromPage(read()) : [];
    for (const text of texts) if (!all.has(text)) all.set(text, name);
  }
  return all;
}
