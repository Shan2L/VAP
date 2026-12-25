// The navigation of every page. Each header only adds what belongs to its page.
(() => {
  const pages = [
    ["/", "环境配置", ["/", "/public/launch.html"]],
    ["/public/workspace.html", "Trace 分析"],
    ["/public/recommend.html", "并行配置推荐", ["/public/recommend.html", "/public/batch.html"]],
  ];
  const here = location.pathname;
  document.currentScript.insertAdjacentHTML(
    "beforebegin",
    '<a class="logo" href="/" aria-label="VAP"><svg viewBox="0 0 36 28" aria-hidden="true"><path d="M1 2h8l9 17L27 2h8L22 26h-8z" fill="#6be1c8"/><path d="M13 2h10l-5 9z" fill="#fff"/></svg>VAP</a>' +
      pages
        .map(([href, name, paths = [href]]) =>
          paths.includes(here)
            ? `<a class="nav current" aria-current="page" href="${href}">${name}</a>`
            : `<a class="nav" href="${href}">${name}</a>`,
        )
        .join("") +
      '<a class="nav toolNav" href="/public/index.html#agent" title="打开 VAP Agent 对话"><svg aria-hidden="true" viewBox="0 0 20 20"><path d="M8.5 2q1 7 7.5 8-6.5 1-7.5 8Q7.5 11 1 10q6.5-1 7.5-8ZM16 1v5m-2.5-2.5h5"/></svg>Agent</a>',
  );
})();
