"""Build a timeline without assigning synthetic vLLM steps to raw GPU events."""

from vap.analysis import attribution as ta
from vap.analysis.breakdown import source_breakdown
from vap.analysis.trace_identity import trace_signature, trace_version
from vap.postprocess.trace import find_merged_trace


def source_workspace(run, meta):
    """No invented step boundaries or causal links for unannotated exports."""
    files, clock = ta.select_trace_files(run / "vllm-profile")
    if not files or any(
        p.is_symlink() or not p.resolve().is_relative_to(run.resolve()) for p in files
    ):
        raise ValueError("Trace 文件不可用")
    sig = trace_signature(files)
    tracks = []
    steps = []
    count = 0
    duration = 0
    for i, file in enumerate(files):
        r = ta.read_rank_trace(file, i)
        if not r.kernels:
            raise ValueError("未找到 GPU 事件")
        lo = min(k.start for k in r.kernels)
        hi = max(k.end for k in r.kernels)
        if hi <= lo:
            raise ValueError("Trace 时间范围无效")
        span = ta.Step("source", lo, hi, False, r.kernels)
        steps.append(span)
        spans = ta.timeline_spans(ta.step_intervals(span, {}, {}), lo, hi)
        tracks.append(
            dict(rank=r.rank, stage=0, file_index=i, origin_us=lo, spans=spans)
        )
        count += len(r.kernels)
        duration = max(duration, hi - lo)
    if trace_signature(files) != sig:
        raise ValueError("Trace 已变化，请刷新")
    t = dict(
        window_us=duration,
        ranks=tracks,
        peers=[],
        links=[],
        matched_total=0,
        sample_index=0,
        median_of=1,
        steps=1,
    )
    return dict(
        single=True,
        source_only=True,
        event_count=count,
        clock_sources={"b": clock},
        target_run=run.name,
        notice="原始 Trace · 各 Rank 按首个 GPU 事件归零，仅用于浏览。"
        + (
            "填写 Decoder 层数后重新分析可查看分层归因。"
            if meta["annotated"]
            else "没有 vLLM 步标记，未推断分层或跨卡同步。"
        ),
        comparison_issues=[],
        downloads=[],
        trace_versions={"b": trace_version(sig)},
        merged_traces={"b": find_merged_trace(run / "vllm-profile") is not None},
        comparison=dict(
            b=dict(run=run.name, model=meta["name"], parallel=""),
            phases=dict(
                source=dict(
                    steps={"b": 0},
                    timeline={"b": t},
                    diagnostics={"b": None},
                    ranks={"b": []},
                    breakdown=source_breakdown(steps),
                )
            ),
        ),
    )
