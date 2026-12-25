// VAP Agent beside the page: it sees what the page tells in window.vapPage().
(() => {
  const link = document.querySelector('.vapBar a[href="/public/index.html#agent"]');
  if (!link) return;
  // A page may give the agent a fixed place; the others get a drawer.
  const place = document.getElementById("agentSide");
  const style = document.createElement("style");
  style.textContent = `
    :root{--agent-dock:clamp(370px,29vw,470px);--agent-left:max(2.5vw,(100vw - var(--vap-limit,1390px))/2)}
    #agentDock{position:fixed;z-index:60;right:0;top:var(--vap-height,54px);bottom:var(--vap-reserved,36px);width:min(var(--agent-dock),100vw);border:solid var(--vap-border,rgba(148,188,232,.14));border-width:0 0 0 1px;background:#0a1220;box-shadow:-18px 0 44px rgba(1,5,14,.74);translate:0;transition:translate .22s cubic-bezier(.22,1,.36,1),width .22s cubic-bezier(.22,1,.36,1),visibility .22s}
    #agentDock[inert]{translate:103%;visibility:hidden}
    .agentWide #agentDock{width:min(980px,94vw)}
    @media(min-width:1100px){body.agentOpen main{width:min(var(--vap-width),100vw - var(--agent-left) - var(--agent-dock) - 18px)!important;margin-left:var(--agent-left)!important;margin-right:auto!important}}
    :is(#agentDock,#agentSide) iframe{display:block;width:100%;height:100%;border:0;color-scheme:dark}
    @media(prefers-reduced-motion:reduce){#agentDock{transition:none}}`;
  document.head.append(style);
  const wide = () => document.body.classList.toggle("agentWide");
  window.vapAgentWide = wide;

  function chat() {
    const frame = document.createElement("iframe");
    frame.src = "/public/index.html#agent";
    frame.title = "VAP Agent 对话";
    return frame;
  }
  const plain = (e) => !(e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button);

  if (place) {
    const SIDE = "vap.agent.side";
    const frame = chat();
    place.append(frame);
    const show = (open) => {
      document.body.classList.toggle("agentClosed", !open);
      link.setAttribute("aria-expanded", String(open));
      try {
        sessionStorage.setItem(SIDE, open ? "open" : "closed");
      } catch {}
      dispatchEvent(new Event("resize"));
    };
    link.addEventListener("click", (e) => {
      if (!plain(e)) return;
      e.preventDefault();
      const tab = document.getElementById("planTab");
      // On a narrow screen the chat is one of the tabs.
      if (tab && !tab.hidden) {
        show(true);
        return tab.click();
      }
      const open = document.body.classList.contains("agentClosed");
      show(open);
      if (open) frame.contentDocument?.getElementById("agent-input")?.focus();
    });
    window.vapAgentClose = () => {
      show(false);
      link.focus();
    };
    let closed = false;
    try {
      closed = sessionStorage.getItem(SIDE) === "closed";
    } catch {}
    show(!closed);
    return;
  }

  const dock = document.createElement("aside");
  dock.id = "agentDock";
  dock.setAttribute("aria-label", "VAP Agent");
  dock.inert = true;
  document.body.append(dock);
  const KEY = "vap.agent.open";
  const chatWindow = () => dock.firstChild?.contentWindow;
  window.vapAgentEvidence = () => chatWindow()?.showEvidence?.();
  window.vapAgentAsk = () => {
    toggle(true);
    const focus = () => {
      window.vapAgentEvidence();
      dock.firstChild.contentDocument?.getElementById("agent-input")?.focus();
    };
    if (chatWindow().showEvidence) focus();
    else dock.firstChild.addEventListener("load", focus, { once: true });
  };
  function toggle(open) {
    const was = document.body.classList.contains("agentOpen");
    if (open && !dock.firstChild) dock.append(chat());
    dock.inert = !open;
    link.setAttribute("aria-expanded", String(open));
    link.classList.toggle("current", open);
    if (document.body.classList.toggle("agentOpen", open) !== was) dispatchEvent(new Event("resize"));
    try {
      sessionStorage.setItem(KEY, open ? "1" : "");
    } catch {}
  }
  link.addEventListener("click", (e) => {
    if (!plain(e)) return;
    e.preventDefault();
    toggle(dock.inert);
  });
  window.vapAgentClose = () => {
    toggle(false);
    link.focus();
  };
  let open = false;
  try {
    open = sessionStorage.getItem(KEY) === "1";
  } catch {}
  toggle(open);
})();
