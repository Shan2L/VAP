export type Run = {
  run_dir: string;
  model: string | null;
  parallel: string | null;
  source: string;
  rank_traces: number;
  timed: boolean;
  updated: number;
};
export type Catalog = { reports: string[]; runs: Run[] };
export type Selection = Map<string, string>;
export type ReportRequest =
  | { report: string }
  | {
      hardware: string;
      runs: { run: string; repeat: string }[];
    };
export type Filter = "all" | "trace" | "timed";

export function visibleRuns(runs: Run[], filter: Filter, search: string) {
  const term = search.trim().toLowerCase();
  return runs.filter(
    (r) =>
      (filter === "all" ||
        (filter === "trace" ? r.rank_traces > 0 : r.timed)) &&
      [r.run_dir, r.model, r.parallel, r.source]
        .join(" ")
        .toLowerCase()
        .includes(term),
  );
}

export function reconcile(selection: Selection, runs: Run[]) {
  const timed = new Set(runs.filter((r) => r.timed).map((r) => r.run_dir));
  return new Map([...selection].filter(([id]) => timed.has(id)));
}

export function measurementRequest(
  hardware: string,
  selection: Selection,
): ReportRequest {
  const runs = [...selection].map(([run, repeat]) => ({
    run,
    repeat: repeat.trim(),
  }));
  if (!runs.length || runs.some((r) => !r.repeat))
    throw Error("请勾选运行，并填写每条记录的轮次。");
  if (!hardware.trim()) throw Error("请填写硬件型号与环境标识。");
  return { runs, hardware: hardware.trim() };
}

export function parseCatalog(data: unknown): Catalog {
  const invalid = () => Error("运行记录格式无效，请检查服务版本。");
  if (
    !data ||
    typeof data !== "object" ||
    !("runs" in data) ||
    !("reports" in data)
  )
    throw invalid();
  const { runs, reports } = data;
  if (
    !Array.isArray(reports) ||
    !reports.every((n) => typeof n === "string") ||
    !Array.isArray(runs) ||
    !runs.every(
      (r) =>
        r &&
        typeof r.run_dir === "string" &&
        typeof r.source === "string" &&
        (r.model == null || typeof r.model === "string") &&
        (r.parallel == null || typeof r.parallel === "string") &&
        Number.isInteger(r.rank_traces) &&
        r.rank_traces >= 0 &&
        Number.isFinite(r.updated) &&
        typeof r.timed === "boolean",
    )
  )
    throw invalid();
  return { reports, runs };
}

export async function request(
  path: string,
  signal: AbortSignal,
  init: RequestInit = {},
): Promise<unknown> {
  const res = await fetch(path, { ...init, signal });
  if (res.status === 401) throw Error("登录已过期，请重新打开 VAP。");
  if (!res.headers.get("content-type")?.includes("application/json"))
    throw Error("服务返回异常 · HTTP " + res.status);
  const data = await res.json();
  if (!res.ok) throw Error(data?.message || "请求失败 · HTTP " + res.status);
  return data;
}

export async function getCatalog(signal: AbortSignal) {
  return parseCatalog(await request("/api/library", signal));
}

export function getReport(params: ReportRequest, signal: AbortSignal) {
  return request("/api/library/scaling", signal, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export async function uploadTrace(
  file: File,
  layers: string,
  signal: AbortSignal,
) {
  if (!file.size || file.size > 2 * 1024 ** 3)
    throw Error("请选择非空文件，最大 2 GiB。");
  const params = new URLSearchParams({
    name: file.name,
    layers: layers || "0",
  });
  const result = await request("/api/library/import?" + params, signal, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: file,
  });
  if (
    !result ||
    typeof result !== "object" ||
    !("run" in result) ||
    typeof result.run !== "string"
  )
    throw Error("未收到导入记录，请刷新后确认。");
  return result.run;
}
