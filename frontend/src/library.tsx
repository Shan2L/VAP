import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  getCatalog,
  getReport,
  measurementRequest,
  reconcile,
  uploadTrace,
  visibleRuns,
} from "./api.ts";
import type { Catalog, Filter, Run, Selection, ReportRequest } from "./api.ts";

type Props = {
  onRun: (id: string) => Promise<void>;
  onReport: (report: unknown) => void;
  onClose: () => void;
};

function RecordRow({
  run: r,
  repeat,
  select,
  open,
}: {
  run: Run;
  repeat: string | undefined;
  select: (repeat?: string) => void;
  open: () => void;
}) {
  const id = r.run_dir;
  const info = [
    r.model ? id : "",
    r.source,
    new Date(r.updated * 1000).toLocaleString(),
    r.rank_traces + " 个 Trace",
    r.timed ? "含计时文件" : "",
  ];
  return (
    <article className="row">
      {r.timed && (
        <input
          aria-label={"选择 " + id}
          type="checkbox"
          checked={repeat !== undefined}
          onChange={(e) => select(e.target.checked ? "" : undefined)}
        />
      )}
      <div className="libName">
        {[r.model || id, r.parallel].filter(Boolean).join(" · ")}
        <small>{info.filter(Boolean).join(" · ")}</small>
      </div>
      {r.timed && (
        <input
          aria-label={id + " 轮次"}
          type="text"
          maxLength={40}
          placeholder="轮次"
          value={repeat ?? ""}
          disabled={repeat === undefined}
          onChange={(e) => select(e.target.value)}
        />
      )}
      {r.rank_traces > 0 && (
        <>
          <a href={"/api/profile/archive?run_dir=" + encodeURIComponent(id)}>
            下载 Trace
          </a>
          <button onClick={open}>查看分析</button>
        </>
      )}
    </article>
  );
}

function TraceInput({
  onFile,
}: {
  onFile: (file: File, layers: string) => void;
}) {
  const layers = useRef<HTMLInputElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  return (
    <div className="libPanel">
      <div className="row">
        <strong>导入一次采集</strong>
        <label className="ml">
          模型层数{" "}
          <input
            ref={layers}
            id="libLayers"
            type="number"
            min="1"
            max="1024"
            placeholder="可选"
          />
        </label>
        <button
          className="libPrimary"
          onClick={() => {
            if (layers.current?.reportValidity()) picker.current?.click();
          }}
        >
          导入 Trace
        </button>
        <input
          type="file"
          ref={picker}
          accept=".json,.gz,.zip"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) onFile(file, layers.current?.value ?? "");
          }}
        />
      </div>
      <p>
        单卡选 JSON 或 JSON.GZ，多卡选含各 Rank 原始 .trace.json 或
        .trace.json.gz 的 ZIP。上限 2 GiB，文件保存在 VAP
        所在机器。缺少步标记或模型层数时仅浏览事件。
      </p>
    </div>
  );
}

function Library({ onRun, onReport, onClose }: Props) {
  const [catalog, setCatalog] = useState<Catalog>({ runs: [], reports: [] });
  const [selection, setSelection] = useState<Selection>(new Map());
  const [hardware, setHardware] = useState("");
  const [report, setReport] = useState("");
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [error, setError] = useState("");
  const [progress, setProgress] = useState("");
  const pending = useRef<AbortController | null>(null);
  const busy = Boolean(progress);
  const rows = visibleRuns(catalog.runs, filter, search);
  const timed = catalog.runs.some((r) => r.timed);

  async function perform(
    message: string,
    fn: (signal: AbortSignal) => Promise<void>,
  ) {
    if (pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setProgress(message);
    setError("");
    try {
      await fn(controller.signal);
    } catch (err) {
      if (!controller.signal.aborted)
        setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (pending.current === controller) {
        pending.current = null;
        setProgress("");
      }
    }
  }
  function reload() {
    return perform("正在读取实验记录…", async (signal) => {
      const next = await getCatalog(signal);
      if (signal.aborted) return;
      setCatalog(next);
      setReport((prev) =>
        next.reports.includes(prev) ? prev : (next.reports[0] ?? ""),
      );
      setSelection((prev) => reconcile(prev, next.runs));
    });
  }
  useEffect(() => {
    void reload();
    return () => {
      pending.current?.abort();
      pending.current = null;
    };
  }, []);
  function showReport(params: () => ReportRequest) {
    void perform("正在读取实测结果…", async (signal) => {
      const data = await getReport(params(), signal);
      if (!signal.aborted) onReport(data);
    });
  }
  return (
    <>
      <div className="row">
        <h2 id="libTitle">实验记录</h2>
        <button className="ml" disabled={busy} onClick={reload}>
          刷新
        </button>
        <button onClick={onClose}>关闭</button>
      </div>
      <div id="libFeedback" role="status">
        {error || progress}
      </div>
      <fieldset disabled={busy} aria-busy={busy}>
        <TraceInput
          onFile={(file, layers) =>
            void perform("正在上传并校验 GPU 事件…", async (signal) => {
              const id = await uploadTrace(file, layers, signal);
              if (!signal.aborted) await onRun(id);
            })
          }
        />
        {catalog.reports.length > 0 && (
          <div className="row">
            <strong>实测报告</strong>
            <select
              aria-label="实测报告"
              id="libReport"
              className="ml"
              value={report}
              onChange={(e) => setReport(e.target.value)}
            >
              {catalog.reports.map((name) => (
                <option key={name}>{name}</option>
              ))}
            </select>
            <button onClick={() => showReport(() => ({ report }))}>
              查看扩展诊断
            </button>
          </div>
        )}
        <div className="row libFilter">
          <strong>最近运行</strong>
          <span id="libCount">
            {rows.length} / {catalog.runs.length} 条
          </span>
          <input
            className="ml"
            type="search"
            aria-label="搜索运行"
            placeholder="搜索模型、运行名或并行方式"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select
            aria-label="筛选运行"
            value={filter}
            onChange={(e) => setFilter(e.target.value as Filter)}
          >
            <option value="all">全部</option>
            <option value="trace">含 Trace</option>
            <option value="timed">含计时</option>
          </select>
        </div>
        <div id="libList">
          {!rows.length && !busy && !error && (
            <p>
              {catalog.runs.length
                ? "没有匹配的运行，请调整筛选条件。"
                : "还没有运行。可以导入 Trace，或从实验启动页开始。"}
            </p>
          )}
          {rows.map((r) => (
            <RecordRow
              key={r.run_dir}
              run={r}
              repeat={selection.get(r.run_dir)}
              select={(repeat) =>
                setSelection((prev) => {
                  const next = new Map(prev);
                  if (repeat === undefined) next.delete(r.run_dir);
                  else next.set(r.run_dir, repeat);
                  return next;
                })
              }
              open={() => void perform("正在打开运行…", () => onRun(r.run_dir))}
            />
          ))}
        </div>
        {timed && (
          <div id="libBench">
            <p>
              已选 {selection.size}{" "}
              条，含筛选隐藏项。请勾选相同硬件上的无采集计时，同一轮的不同 TP
              使用相同编号，例如 p1。
            </p>
            <div className="row">
              <input
                aria-label="硬件型号与环境标识"
                placeholder="硬件型号与环境标识"
                maxLength={100}
                value={hardware}
                onChange={(e) => setHardware(e.target.value)}
              />
              <button
                className="ml"
                disabled={!selection.size}
                onClick={() => setSelection(new Map())}
              >
                清空选择
              </button>
              <button
                className="libPrimary"
                disabled={!selection.size}
                onClick={() =>
                  showReport(() => measurementRequest(hardware, selection))
                }
              >
                生成扩展诊断
              </button>
            </div>
          </div>
        )}
      </fieldset>
    </>
  );
}

export function mount(dialog: HTMLDialogElement, callbacks: Props) {
  const root = createRoot(dialog);
  dialog.addEventListener("close", () => root.unmount(), { once: true });
  root.render(<Library {...callbacks} />);
}
