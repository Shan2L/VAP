// Shared log drawer. Keep the main page mounted during log inspection.
(() => {
  if (location.protocol === "file:") return;
  const host = document.createElement("vap-console");
  document.body.append(host);
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
    <style>
      :host{display:block;position:fixed;z-index:35;inset:auto 0 0;height:var(--dock-h);font:500 12px/1.45 var(--vap-sans,system-ui);font-variant-numeric:tabular-nums;color:#dce9f9;background:rgba(8,14,25,.92);backdrop-filter:blur(14px);box-shadow:0 -10px 28px rgba(1,6,15,.55);color-scheme:dark}
      :host([hidden]),[hidden]{display:none!important}
      *{box-sizing:border-box}
      #bar,#tools,button,a{display:flex;align-items:center;gap:7px}
      #bar{height:36px;padding:0 max(2.5vw, (100vw - 1390px)/2);background:linear-gradient(100deg,rgba(15,27,44,.94),rgba(10,18,31,.96));border-top:1px solid rgba(148,188,232,.15);box-shadow:inset 0 1px 0 rgba(255,255,255,.04);gap:12px;cursor:pointer}
      #title{color:#eaf6ff;font-weight:600}
      #title .icon{color:#74e6cd}
      #state{white-space:nowrap;display:inline-flex;align-items:center;gap:7px;font-size:11.5px;color:#a9bdd3}
      #state:before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor;box-shadow:0 0 7px currentColor}
      #state[data-state=active]{color:#6be1c8}
      #state[data-state=error]{color:#ff95a3}
      #name{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#a5bbd4;font:12px var(--vap-mono,monospace)}
      .spacer{flex:1}
      button,a{border:0;border-radius:6px;padding:0 8px;background:transparent;color:#b4c7dd;font:inherit;text-decoration:none;cursor:pointer;white-space:nowrap;min-height:26px;transition:background .15s,color .15s}
      button:hover,a:hover{color:white;background:rgba(148,188,232,.12)}
      #tbLink{border:1px solid rgba(107,225,200,.32);background:rgba(20,58,64,.55);color:#9ef5e1;font-size:11.5px}
      #tbLink:hover{background:rgba(26,76,82,.8);color:#eafffa}
      :focus-visible{outline:2px solid #85dbc9;outline-offset:-2px}
      button:disabled{opacity:.45;cursor:default}
      .icon{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round;flex:none}
      #stop{border:1px solid #7a4048;color:#ffa9b3;padding:0 11px}#stop:hover{background:#4a232b}
      #title{padding-left:2px}#expand{gap:6px}
      #grip{position:absolute;top:-4px;height:9px;left:0;right:0;cursor:ns-resize;touch-action:none}
      #grip:after{content:"";display:block;height:3px;width:55px;border-radius:8px;margin:3px auto;background:#516b85}
      #grip:hover:after,#grip:focus:after{background:#74e6cd}
      #panel{height:calc(100% - 36px);display:grid;grid-template-rows:auto minmax(0,1fr)}
      #tools{padding:4px 2.5vw;background:#0c1726;border-block:1px solid #213549;gap:5px;overflow-x:auto;scrollbar-width:thin}
      #tools button[aria-pressed=true]{color:#86efd6;background:#173a40}
      #tools .channel{padding:0 12px}
      #text{margin:0;overflow:auto;padding:11px 2.5vw 18px;color:#c7d8ec;background:#080f1a;font:12px/1.65 var(--vap-mono,monospace);white-space:pre-wrap;overflow-wrap:anywhere;tab-size:4;overscroll-behavior:contain;scrollbar-color:#354f6c transparent}
      #text.empty{color:#91a7c1}
      #hint{font-size:11px;color:#a0b4ca;white-space:nowrap}
      @media(max-width:760px){#bar{gap:6px}#hint,#expand span,.optional{display:none}#tools .channel{padding:0 7px}#tools{gap:3px}#name{font-size:11px}}
      @media(max-width:450px){#name{display:none}}
    </style>
    <div id="grip" role="separator" aria-label="调整控制台高度" aria-orientation="horizontal" tabindex="0" hidden></div>
    <div id="bar">
      <button id="title" aria-controls="panel" aria-expanded="false" aria-keyshortcuts="Control+Backquote">
        <svg class="icon" viewBox="0 0 20 20"><rect x="1.5" y="3" width="17" height="14" rx="3"/><path d="m5 7 3 3-3 3m5 0h4"/></svg>控制台
      </button>
      <span id="state" role="status">读取状态…</span><span id="name"></span>
      <span class="spacer"></span>
      <a id="tbLink" href="/tensorboard/" target="_blank" rel="noopener" hidden>TensorBoard ↗</a>
      <button id="stop" hidden>停止实验</button>
      <a id="standalone" href="/public/index.html#console" title="打开完整日志页，含 TensorBoard 和 Perfetto" aria-label="打开完整日志页"><svg class="icon" viewBox="0 0 20 20"><path d="M8 4H3v13h13v-5m-6-2 7-7m-6 0h6v6"/></svg></a>
      <button id="max" aria-label="最大化控制台" title="最大化控制台" hidden></button>
      <button id="expand" aria-controls="panel" aria-expanded="false"></button>
    </div>
    <section id="panel" aria-label="实验日志" hidden>
      <div id="tools" role="group" aria-label="日志类型">
        <button class="channel">运行日志</button><button class="channel">部署日志</button><button class="channel">压测日志</button>
        <span class="spacer"></span><span id="hint"></span>
        <button id="follow">跟随最新</button>
        <button id="copy" class="optional">复制</button>
        <a id="download" download>下载</a>
      </div>
      <pre tabindex="0" id="text" aria-label="日志内容"></pre>
    </section>`;
  const $ = (id) => root.getElementById(id);
  const tabs = Array.from(root.querySelectorAll(".channel"));
  const files = ["vap_log.txt", "vllm_deploy.log", "vllm_bench.log"];
  const key = "vap.console.layout";
  const external = document.body.classList.contains("vapControl");
  let saved = {};
  try {
    saved = JSON.parse(sessionStorage.getItem(key)) || {};
  } catch {}
  let expanded = saved.open === true,
    full = false,
    height = Number(saved.height) || 280,
    channel = files[saved.channel] ? saved.channel : 0,
    latest,
    timer,
    inFlight = false;
  const text = $("text"),
    positions = files.map(() => ({ follow: true, top: 0 }));
  const icon = (d) =>
    '<svg class="icon" viewBox="0 0 20 20"><path d="' + d + '"/></svg>';
  const cap = () => Math.max(140, Math.floor(innerHeight * 0.72));
  const clamp = (n) => Math.min(cap(), Math.max(140, n));
  function remember() {
    try {
      sessionStorage.setItem(
        key,
        JSON.stringify({ open: expanded, height, channel }),
      );
    } catch {}
  }
  function resize() {
    const h = host.hidden
      ? 0
      : !expanded
        ? 36
        : full
          ? innerHeight
          : clamp(height);
    host.style.setProperty("--dock-h", h + "px");
    document.documentElement.style.setProperty(
      "--vap-reserved",
      (full && !host.hidden ? 36 : h) + "px",
    );
    $("grip").setAttribute("aria-valuenow", h);
    $("grip").setAttribute("aria-valuemin", 140);
    $("grip").setAttribute("aria-valuemax", cap());
    if (expanded && positions[channel].follow)
      text.scrollTop = text.scrollHeight;
  }
  function layout() {
    // Inside the agent panel the page around it already has a console.
    host.hidden = external && (document.body.dataset.page !== "agent" || window !== window.parent);
    $("panel").hidden = $("max").hidden = !expanded;
    $("grip").hidden = !expanded || full;
    $("max").title = full ? "还原高度" : "最大化控制台";
    $("max").setAttribute("aria-label", $("max").title);
    $("max").innerHTML = icon(
      full ? "M3 7h10v10H3zM7 7V3h10v10h-4" : "M3 3h14v14H3z",
    );
    $("expand").innerHTML =
      "<span>" +
      (expanded ? "收起" : "展开") +
      "</span>" +
      icon(expanded ? "M5 8l5 5 5-5" : "M5 12l5-5 5 5");
    $("expand").title = expanded ? "收起控制台" : "展开控制台";
    $("expand").setAttribute("aria-label", $("expand").title);
    for (const button of [$("title"), $("expand")])
      button.setAttribute("aria-expanded", String(expanded && !host.hidden));
    resize();
    showLog();
  }
  function toggle() {
    expanded = !expanded;
    full = false;
    remember();
    layout();
    if (expanded) refresh();
  }
  function follow(on) {
    positions[channel].follow = on;
    $("follow").setAttribute("aria-pressed", String(on));
  }
  function showLog() {
    if (!expanded || host.hidden) return;
    const file = files[channel],
      info = latest?.logs?.[file];
    const content = info?.content || (!channel && latest?.output) || "";
    const data =
      latest?.failure && channel < 2
        ? content + "\n\n实验失败：" + latest.failure
        : content;
    const message =
      data ||
      (latest?.running
        ? "正在等待日志…"
        : "暂无日志，实验运行后将在这里显示。");
    tabs.forEach((tab, i) =>
      tab.setAttribute("aria-pressed", String(i === channel)),
    );
    $("copy").disabled = !data;
    $("download").hidden = !info?.exists;
    $("download").href =
      "/api/log-file/download?name=" + encodeURIComponent(file);
    $("hint").textContent = info?.truncated ? "仅显示末尾 · 下载完整日志" : "";
    text.classList.toggle("empty", !data);
    if (text.textContent !== message) text.textContent = message;
    const pos = positions[channel];
    follow(pos.follow);
    text.scrollTop = pos.follow ? text.scrollHeight : pos.top;
  }
  function update(state) {
    if (latest?.run_dir !== state.run_dir)
      positions.forEach((p) => {
        p.top = 0;
        p.follow = true;
      });
    latest = state;
    const badge = $("state");
    badge.dataset.state = state.running
      ? "active"
      : state.exit_code
        ? "error"
        : "";
    badge.textContent = state.running
      ? state.stop_requested
        ? "停止中"
        : "运行中"
      : state.exit_code === 0
        ? "已完成"
        : state.exit_code != null
          ? state.failure
            ? "失败"
            : "已结束 · " + state.exit_code
          : "空闲";
    $("stop").hidden = !state.running || state.stop_requested;
    $("tbLink").hidden = !state.tensorboard_ready;
    if ($("stop").hidden && sure) settle();
    $("name").textContent =
      state.failure || (state.run_dir || "").split("/").pop();
    $("name").title = $("name").textContent;
    showLog();
  }
  async function refresh() {
    if (external) {
      if (!host.hidden) document.dispatchEvent(new Event("vap-log-refresh"));
      return;
    }
    if (inFlight || document.hidden) return;
    clearTimeout(timer);
    inFlight = true;
    try {
      const res = await fetch("/api/run/status", { cache: "no-store" });
      if (!res.ok) throw Error();
      update(await res.json());
    } catch {
      $("state").textContent = "状态不可用";
      $("state").dataset.state = "error";
    } finally {
      inFlight = false;
      timer = setTimeout(
        refresh,
        latest?.running ? (expanded ? 2500 : 6000) : 20000,
      );
    }
  }
  let sure = null;
  function settle() {
    clearTimeout(sure);
    sure = null;
    $("stop").textContent = "停止实验";
  }
  $("stop").onclick = async () => {
    if (!sure) {
      $("stop").textContent = "再点一次确认停止";
      sure = setTimeout(settle, 4000);
      return;
    }
    settle();
    $("stop").disabled = true;
    try {
      const res = await fetch("/api/run/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      if (!res.ok) throw Error((await res.json()).message);
      refresh();
    } catch (error) {
      $("name").textContent = "没有停止：" + (error.message || "请求失败");
    }
    $("stop").disabled = false;
  };
  $("bar").onclick = (e) => {
    if (!e.target.closest("#max,#stop,a")) toggle();
  };
  $("max").onclick = (event) => {
    // layout() replaces the clicked SVG before the event reaches the bar.
    event.stopPropagation();
    full = !full;
    layout();
  };
  tabs.forEach(
    (tab, i) =>
      (tab.onclick = () => {
        channel = i;
        remember();
        showLog();
      }),
  );
  $("follow").onclick = () => {
    follow(!positions[channel].follow);
    showLog();
  };
  text.onscroll = () => {
    if (!expanded || host.hidden) return;
    positions[channel].top = text.scrollTop;
    if (text.scrollHeight - text.scrollTop - text.clientHeight > 24)
      follow(false);
  };
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(text.textContent);
      $("copy").textContent = "已复制";
    } catch {
      $("copy").textContent = "复制失败";
    }
    setTimeout(() => ($("copy").textContent = "复制"), 1300);
  };
  const grip = $("grip");
  grip.onpointerdown = (e) => {
    if (e.button === 0) grip.setPointerCapture(e.pointerId);
  };
  grip.onpointermove = (e) => {
    if (!grip.hasPointerCapture(e.pointerId)) return;
    height = clamp(innerHeight - e.clientY);
    resize();
  };
  grip.onlostpointercapture = remember;
  grip.onkeydown = (e) => {
    if (!["ArrowUp", "ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    height = clamp(clamp(height) + (e.key === "ArrowUp" ? 24 : -24));
    resize();
    remember();
  };
  document.addEventListener("keydown", (e) => {
    if (
      host.hidden ||
      e.defaultPrevented ||
      e.isComposing ||
      document.querySelector("dialog[open]")
    )
      return;
    if (e.ctrlKey && e.code === "Backquote") {
      e.preventDefault();
      toggle();
    }
    if (e.key === "Escape" && expanded && (full || root.activeElement)) {
      if (full) {
        full = false;
        layout();
      } else {
        toggle();
        $("title").focus();
      }
    }
  });
  window.addEventListener("resize", resize);
  if (external)
    window.addEventListener("hashchange", () => {
      layout();
      if (!host.hidden) refresh();
    });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !external) refresh();
  });
  window.addEventListener("pageshow", (e) => {
    if (e.persisted) refresh();
  });
  window.vapDock = {
    update,
    refresh,
    open() {
      if (!expanded) toggle();
      else refresh();
    },
  };
  layout();
  if (!external || !host.hidden) refresh();
})();
