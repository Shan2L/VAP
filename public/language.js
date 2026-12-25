// Shows VAP in English. The code keeps its Chinese texts and english.js holds the
// translations; this turns every text into English right before it is painted, no matter
// whether a page or the server wrote it. In Chinese nothing here runs.
(() => {
  const KEY = "vap.language", HAN = /[\u4e00-\u9fff]/, MARKS = /[，。；：、（）「」“”？！]/;
  const SHOWN = ["title", "aria-label", "placeholder", "alt", "aria-valuetext", "label"];
  const PUNCTUATION = { "，": ", ", "。": ". ", "；": "; ", "：": ": ", "、": ", ", "（": " (", "）": ") ", "「": '"', "」": '"', "“": '"', "”": '"', "？": "? ", "！": "! " };
  // Written by people or programs, not by VAP.
  const FOREIGN = "pre, code, textarea, script, style, [translate=no], .agent-message.user .agent-markdown";
  let now = "zh", templates = null, exact = null, loose = null;
  const known = new Map();
  try {
    now = localStorage.getItem(KEY) === "en" ? "en" : "zh";
  } catch {}

  function prepare() {
    exact = new Map();
    templates = [];
    loose = new Map();
    const all = Object.entries(window.vapEnglish || {});
    // A sentence added to another one, on its own.
    for (const [from, to] of [...all]) if (from.startsWith("。")) all.push([from.slice(1), to.replace(/^\.\s*/, "")]);
    for (const [from, to] of all) {
      if (!/\{\d\}/.test(from)) {
        exact.set(from, to);
        continue;
      }
      // Holes next to each other can not be told apart, so the first one takes both.
      const holes = [], parts = from.replace(/(\{\d\})(?:\{\d\})+/g, "$1").split(/\{(\d)\}/);
      let source = "";
      parts.forEach((part, i) => {
        if (i % 2) holes.push(part);
        source += i % 2 ? "(.*?)" : part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/^ | $/g, "\\s*");
      });
      const fixed = parts.filter((_, i) => i % 2 === 0);
      templates.push({ size: fixed.join("").length, key: fixed.reduce((a, b) => (b.length > a.length ? b : a)), pattern: new RegExp("^" + source + "$", "s"), holes, opens: !fixed[0], to });
      // A value in its own tag leaves the words around it on their own.
      const words = to.split(/\{(\d)\}/);
      if (words.length === parts.length && holes.every((hole, i) => words[2 * i + 1] === hole))
        fixed.forEach((from, i) => (from.match(/[\u4e00-\u9fff]/g) || []).length > 2 && loose.set(from.trim(), words[2 * i].trim()));
    }
    templates.sort((a, b) => b.size - a.size);
    known.clear();
  }
  const clean = (text) => !HAN.test(text);
  const marks = (text) => text.replace(/[，。；：、（）「」“”？！]/g, (m) => PUNCTUATION[m]);
  // "3 run(s)" and "1 run(s)" as people write them.
  const count = (text) =>
    text.replace(/\((e?s)\)/g, (_, ending, at) => (/(^|[^\d.,])1\D*$/.test(text.slice(0, at)) ? "" : ending));
  const space = (text) => text.replace(/ {2,}/g, " ").replace(/ ([,.;:?!)])(?=\s|$)/g, "$1").replace(/\( /g, "(").replace(/([a-z)%\d][.!?])(?=[A-Z][a-z])/g, "$1 ");

  // English, or null when a part of the text is not known.
  function whole(text, depth = 0) {
    if (exact.has(text)) return exact.get(text);
    if (clean(text)) return marks(text);
    if (depth > 3) return null;
    for (const { key, pattern, holes, opens, to } of templates) {
      if (!text.includes(key)) continue;
      const found = pattern.exec(text);
      // A first hole that swallows another clause belongs to a list of texts.
      if (!found || (opens && (/^\s*[，；。：·]/.test(found[1]) || (/[，；。]./s.test(found[1]) && HAN.test(found[1]) && !/[，；。：]\s*$/.test(found[1]))))) continue;
      if (found.some((value, i) => i && /^\s*→|→\s*$/.test(value))) continue;
      const values = {};
      if (holes.every((hole, i) => (values[hole] = part(found[i + 1], depth + 1)) !== null)) return to.replace(/\{(\d)\}/g, (_, hole) => values[hole] ?? "");
    }
    return null;
  }
  function part(text, depth = 0) {
    const core = text.trim();
    if (!core) return text;
    let done = whole(core, depth);
    if (done === null && depth) {
      done = pieces(core, depth);
      if (!clean(done)) return null;
    }
    return done === null ? null : text.replace(core, () => done);
  }
  // Texts joined while the page runs: from the left, always the longest one that is known.
  // Names nobody can translate stay as they are.
  const CUTS = [/([。；！？，：、（）]| · | → | \| |\/)/, /(\s)/];
  function pieces(text, depth = 0, level = 0) {
    const cut = text.split(CUTS[level]).filter(Boolean);
    // A long list is not one text; looking further ahead would only cut it at a random place.
    const sentences = cut.length > 30 && !level ? text.split(/(?<=[；。])/) : [];
    if (sentences.length > 1) return sentences.map((one) => pieces(one, depth)).join(" ");
    let out = "";
    for (let i = 0; i < cut.length; ) {
      let end = Math.min(cut.length, i + 30), done = null;
      for (; end > i; end--) {
        const words = cut.slice(i, end).join("");
        if (words.trim() && (end === i + 1 || HAN.test(words)) && (done = whole(words.trim(), depth + 1)) !== null) {
          done = words.replace(words.trim(), () => done);
          break;
        }
      }
      if (done === null) {
        end = i + 1;
        done = level + 1 < CUTS.length && HAN.test(cut[i]) ? pieces(cut[i], depth + 1, level + 1) : marks(cut[i]);
      }
      out += (/[.,;:?!)]$/.test(out) && /^[\w"(]/.test(done) ? " " : "") + done;
      i = end;
    }
    return out;
  }
  function english(text, strict = false) {
    if (!HAN.test(text) && !MARKS.test(text)) return text;
    const memo = strict + text;
    if (known.has(memo)) return known.get(memo);
    const core = text.trim(), flat = core.replace(/\s+/g, " "), found = whole(flat) ?? loose.get(flat) ?? (strict ? null : pieces(flat));
    const done = found === null ? text : text.replace(core, () => space(count(found)));
    if (known.size > 5000) known.clear();
    known.set(memo, done);
    return done;
  }

  // What was Chinese, to go back without a reload.
  const texts = new Map(), names = new Map();
  function text(node) {
    const old = texts.get(node);
    if (old?.to === node.data) return;
    const box = node.parentElement;
    if (!box || (!HAN.test(node.data) && !MARKS.test(node.data)) || box.closest(FOREIGN)) return void texts.delete(node);
    // The same Chinese word can need another one here.
    const to = box.dataset?.en ? node.data.replace(node.data.trim(), box.dataset.en) : english(node.data, Boolean(box.closest(".agent-markdown")));
    if (to === node.data) return;
    // The value of an option without one is its text, and the code relies on it.
    if (box.tagName === "OPTION" && !box.hasAttribute("value")) box.setAttribute("value", node.data.trim());
    texts.set(node, { from: node.data, to });
    node.data = to;
  }
  function attribute(el, name) {
    const value = el.getAttribute(name);
    if (!value || (!HAN.test(value) && !MARKS.test(value)) || el.closest("[translate=no]")) return;
    const to = english(value);
    if (to === value) return;
    if (!names.has(el)) names.set(el, {});
    names.get(el)[name] = { from: value, to };
    el.setAttribute(name, to);
  }
  function tree(root) {
    if (root.nodeType === 3) return text(root);
    if (![1, 9, 11].includes(root.nodeType)) return;
    const walker = document.createTreeWalker(root, 5);
    for (let node = root; node; node = walker.nextNode())
      if (node.nodeType === 3) text(node);
      else if (node.nodeType === 1) for (const name of SHOWN) if (node.hasAttribute(name)) attribute(node, name);
  }
  function forget() {
    // Nodes that left the page would pile up otherwise.
    for (const kept of [texts, names]) for (const node of kept.keys()) if (!node.isConnected) kept.delete(node);
  }
  // Parts of a page with their own root are not seen from outside.
  const roots = [document], OPTIONS = { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: SHOWN };
  const attach = Element.prototype.attachShadow;
  Element.prototype.attachShadow = function (options) {
    const root = attach.call(this, options);
    roots.push(root);
    if (now === "en" && exact) watcher.observe(root, OPTIONS);
    return root;
  };
  let seen = 0;
  const watcher = new MutationObserver((changes) => {
    for (const change of changes)
      if (change.type === "childList") change.addedNodes.forEach(tree);
      else if (change.type === "characterData") text(change.target);
      else attribute(change.target, change.attributeName);
    if ((seen += changes.length) > 4000) {
      seen = 0;
      forget();
    }
  });

  // Texts that never become part of the page.
  for (const name of ["alert", "confirm", "prompt"]) {
    const plain = window[name].bind(window);
    window[name] = (message, ...rest) => plain(now === "en" ? english(String(message ?? "")) : message, ...rest);
  }
  for (const name of ["fillText", "measureText"]) {
    const plain = CanvasRenderingContext2D.prototype[name];
    CanvasRenderingContext2D.prototype[name] = function (words, ...rest) {
      return plain.call(this, now === "en" ? english(String(words)) : words, ...rest);
    };
  }

  function start() {
    prepare();
    document.documentElement.lang = "en";
    for (const root of roots) {
      tree(root);
      watcher.observe(root, OPTIONS);
    }
  }
  function stop() {
    watcher.disconnect();
    document.documentElement.lang = "zh-CN";
    for (const [node, { from, to }] of texts) if (node.data === to) node.data = from;
    for (const [el, kept] of names) for (const [name, { from, to }] of Object.entries(kept)) if (el.getAttribute(name) === to) el.setAttribute(name, from);
    texts.clear();
    names.clear();
  }
  function use(next) {
    if (next === now) return;
    now = next;
    const ready = () => {
      if (now === "en") start();
      else stop();
      label();
      // Charts drawn on a canvas have to be drawn again.
      window.dispatchEvent(new Event("resize"));
      window.dispatchEvent(new CustomEvent("vap:language", { detail: now }));
    };
    if (now === "zh" || window.vapEnglish) return ready();
    const script = document.createElement("script");
    script.src = "/public/english.js";
    script.onload = ready;
    script.onerror = () => {
      now = "zh";
      label();
    };
    document.head.append(script);
  }

  let button = null;
  function label() {
    if (!button) return;
    button.textContent = now === "en" ? "中文" : "English";
    button.lang = now === "en" ? "zh-CN" : "en";
  }
  document.addEventListener("DOMContentLoaded", () => {
    const bar = document.querySelector("header");
    if (!bar) return;
    button = document.createElement("button");
    button.type = "button";
    button.className = "language";
    button.setAttribute("translate", "no");
    button.onclick = () => {
      const next = now === "en" ? "zh" : "en";
      try {
        localStorage.setItem(KEY, next);
      } catch {}
      use(next);
    };
    label();
    bar.append(button);
  });
  // The Agent panel and other tabs follow.
  window.addEventListener("storage", (event) => event.key === KEY && use(event.newValue === "en" ? "en" : "zh"));

  window.vapLanguage = { now: () => now, text: (words) => (now === "en" ? english(words) : words) };
  if (now === "en") {
    // Before anything of the page is painted.
    document.write('<script src="/public/english.js"><\/script>');
    document.write("<script>window.vapLanguage.start()<\/script>");
    window.vapLanguage.start = start;
  }
})();
