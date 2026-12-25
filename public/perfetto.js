// Hands the trace of the open run to ui.perfetto.dev through postMessage.
(() => {
  const UI = "https://ui.perfetto.dev",
    button = $("perfetto"),
    menu = $("perfettoMenu");

  function choices() {
    return (payload.single ? ["b"] : ["a", "b"]).flatMap((side) => {
      const run = payload.comparison[side].run,
        head = payload.single ? "" : side.toUpperCase() + " · ";
      if (payload.merged_traces?.[side]) return [{ label: head + "全部 Rank", title: run, query: { run } }];
      const ranks = Object.values(payload.comparison.phases).map((p) => p.timeline?.[side]?.ranks).find((r) => r?.length) || [];
      return ranks.map((r) => ({
        label: head + "Rank " + r.rank,
        title: run + " · Rank " + r.rank,
        query: { run, file_index: r.file_index, version: payload.trace_versions[side] },
      }));
    });
  }

  function ready(view) {
    return new Promise((resolve, reject) => {
      const stop = (done, value) => {
        clearInterval(ping);
        clearTimeout(limit);
        removeEventListener("message", hear);
        done(value);
      };
      const hear = (e) => e.origin === UI && e.source === view && e.data === "PONG" && stop(resolve);
      const ping = setInterval(() => {
        if (view.closed) stop(reject, new Error("Perfetto 窗口已关闭"));
        else view.postMessage("PING", UI);
      }, 250);
      const limit = setTimeout(() => stop(reject, new Error("30 秒内没有连上 ui.perfetto.dev，请检查网络")), 30000);
      addEventListener("message", hear);
    });
  }

  async function load(query) {
    const answer = await fetch("/api/analysis/trace?" + new URLSearchParams(query));
    if (!answer.ok) throw new Error((await answer.json().catch(() => ({}))).message || "读不到 Trace 文件");
    return answer.arrayBuffer();
  }

  async function open({ title, query }) {
    const view = window.open(UI, "_blank");
    if (!view) {
      $("status").textContent = "浏览器拦住了新窗口，请允许本站弹出窗口后再点一次。";
      return;
    }
    button.disabled = true;
    button.textContent = "正在打开…";
    try {
      const [buffer] = await Promise.all([load(query), ready(view)]);
      view.postMessage({ perfetto: { buffer, title } }, UI, [buffer]);
    } catch (error) {
      view.close();
      $("status").textContent = "没能用 Perfetto 打开：" + error.message;
    } finally {
      button.disabled = false;
      button.textContent = "Perfetto ↗";
    }
  }

  button.onclick = () => {
    const list = choices();
    if (!list.length) $("status").textContent = "这次实验没有可以打开的 Trace 文件。";
    if (list.length < 2) return list.length && open(list[0]);
    menu.replaceChildren(
      ...list.map((choice) => {
        const item = document.createElement("button");
        item.type = "button";
        item.textContent = choice.label;
        item.title = choice.title;
        item.onclick = () => {
          menu.hidePopover();
          open(choice);
        };
        return item;
      }),
    );
    menu.showPopover();
    const at = button.getBoundingClientRect();
    menu.style.top = at.bottom + 5 + "px";
    menu.style.left = Math.max(8, at.right - menu.offsetWidth) + "px";
  };
})();
