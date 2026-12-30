"""事故级评测入口：在录制回放窗口上检查根因、故障类型与证据链。

用法：
    python -m eval.run_incident_eval --dry-run
    python -m eval.run_incident_eval --incident payment-failure-20261123
    python -m eval.run_incident_eval --incident payment-failure-20261123 --case-id inc-pay-001
    python -m eval.run_incident_eval --incident payment-failure-20261123 --min-evidence 0.6

一个进程只回放一个 incident；数据集里不同 incident 请分多次运行。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from eval.metrics.incident import aggregate_incident_results
from eval.schemas import IncidentCase, IncidentCaseResult
from utils.observability import configure_langsmith, flush_traces

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "eval" / "datasets" / "incidents.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval" / "results"


def load_cases(path: Path) -> list[IncidentCase]:
    cases: list[IncidentCase] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                cases.append(IncidentCase.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no} 用例格式错误: {exc}") from exc
    ids = [case.id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"用例 id 重复: {', '.join(duplicates)}")
    return cases


def filter_cases(
    cases: list[IncidentCase],
    incident: str | None,
    tags: list[str] | None,
    case_ids: list[str] | None,
    limit: int | None,
) -> list[IncidentCase]:
    selected = [case for case in cases if incident is None or case.incident_id == incident]
    if tags:
        tag_set = set(tags)
        selected = [case for case in selected if tag_set & set(case.tags)]
    if case_ids:
        wanted = set(case_ids)
        selected = [case for case in selected if case.id in wanted]
    if limit is not None:
        selected = selected[:limit]
    return selected


def _resolve(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AIOps 事故级回放评测")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--incident", default=None, help="录制窗口 id（必填，除 dry-run 外）")
    parser.add_argument("--case-id", action="append", default=None, dest="case_ids")
    parser.add_argument("--tags", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--min-evidence", type=float, default=0.5)
    parser.add_argument("--min-tool-recall", type=float, default=0.5)
    parser.add_argument("--fail-under", type=float, default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser


def _truncate(text: str, limit: int = 1200) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def write_report(
    output_dir: Path,
    incident: str,
    cases: list[IncidentCase],
    results: list[IncidentCaseResult],
    aggregates: dict,
    meta: dict,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"incident_eval_{incident}_{stamp}.json"
    md_path = output_dir / f"incident_eval_{incident}_{stamp}.md"

    payload = {
        "incident": incident,
        "generated_at": datetime.now().isoformat(),
        "aggregates": aggregates,
        "meta": meta,
        "cases": [case.model_dump(mode="json") for case in cases],
        "results": [result.model_dump(mode="json") for result in results],
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 事故级评测报告",
        "",
        f"- 录制窗口：`{incident}`",
        f"- 生成时间：{payload['generated_at']}",
        f"- 用例数：{aggregates['total']}，通过：{aggregates['passed']} "
        f"（{aggregates['pass_rate']:.1%}）",
        f"- 根因准确率 / 故障类型准确率：{aggregates['root_cause_accuracy']:.1%} / "
        f"{aggregates['fault_type_accuracy']:.1%}",
        f"- 证据覆盖率：{aggregates['evidence_coverage']:.1%}",
        f"- 证据归因覆盖率：{aggregates['attributed_evidence_coverage']:.1%}",
        f"- 事故闭环覆盖 / 通过率：{aggregates['closure_coverage']:.1%} / "
        f"{aggregates['closure_pass_rate']:.1%}",
        f"- 工具召回 / 精确率：{aggregates['tool_recall']:.1%} / "
        f"{aggregates['tool_precision']:.1%}",
        f"- 工具参数准确率：{aggregates['tool_arg_accuracy']:.1%}",
        f"- 重复 / 失败工具调用：{aggregates['trajectory_duplicate_call_count']} / "
        f"{aggregates['trajectory_failed_call_count']}",
        f"- 延迟 p50 / p95：{aggregates['latency_p50_ms']:.0f} ms / "
        f"{aggregates['latency_p95_ms']:.0f} ms",
        f"- 输入 / 输出 tokens：{aggregates['input_tokens']} / "
        f"{aggregates['output_tokens']}",
        f"- 异常：{aggregates['errors']}",
        "",
        "| case | 根因 | 故障类型 | 证据 | 归因 | 闭环 | 工具召回 | 参数 | 通过 | 延迟(ms) | tokens(in/out) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            "| {case} | {root} | {fault} | {evidence:.0%} | {attribution:.0%} | {closure:.0%} | {recall:.0%} | {args:.0%} | {passed} | {lat} | {itok}/{otok} |".format(
                case=result.case_id,
                root="✅" if result.root_cause_hit else "❌",
                fault="✅" if result.fault_type_hit else "❌",
                evidence=result.evidence_coverage,
                attribution=result.attributed_evidence_coverage,
                closure=result.closure_coverage,
                recall=result.tool_recall,
                args=result.tool_arg_accuracy,
                passed="✅" if result.passed else "❌",
                lat=f"{result.latency_ms:.0f}",
                itok=result.input_tokens,
                otok=result.output_tokens,
            )
        )

    lines.extend(["", "## 逐条详情", ""])
    for case, result in zip(cases, results):
        lines.extend(
            [
                f"### {case.id}",
                "",
                f"- 问题：{case.query}",
                f"- Trace ID：`{result.trace_id or 'n/a'}`",
                f"- 期望根因：`{case.root_cause_service}`；故障类型：`{case.fault_type}`",
                f"- 工具调用：{', '.join(call.name for call in result.tool_calls) or '（无）'}",
                f"- 证据命中：{json.dumps(result.evidence_hits, ensure_ascii=False)}",
                f"- 证据归因：{json.dumps(result.evidence_attribution, ensure_ascii=False)}",
                f"- 闭环检查：{json.dumps(result.closure_checks, ensure_ascii=False)}",
                f"- 轨迹指标：{json.dumps({key: value for key, value in result.trajectory.items() if key != 'trajectory_steps'}, ensure_ascii=False)}",
                "- 逐步工具轨迹：",
            ]
        )
        if result.trajectory.get("trajectory_steps"):
            lines.extend([
                "",
                "| # | 工具 | 参数 | 状态 | 结果字符数 | call_id |",
                "|---:|---|---|---|---:|---|",
            ])
            for step in result.trajectory["trajectory_steps"]:
                lines.append(
                    "| {index} | `{tool}` | `{args}` | {status} | {chars} | `{call_id}` |".format(
                        index=step["index"], tool=step["tool"],
                        args=json.dumps(step["args"], ensure_ascii=False),
                        status=step["status"], chars=step["result_chars"],
                        call_id=step.get("call_id") or "",
                    )
                )
        if result.error:
            lines.append(f"- 异常：`{result.error.splitlines()[0]}`")
        lines.extend(["", "```text", _truncate(result.answer), "```", ""])

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    args = build_parser().parse_args()
    dataset = _resolve(args.dataset)
    if not dataset.exists():
        print(f"[incident] 数据集不存在：{dataset}", file=sys.stderr)
        return 2

    all_cases = load_cases(dataset)
    incidents = sorted({case.incident_id for case in all_cases})
    incident = args.incident
    if not incident and not args.dry_run:
        print(
            "[incident] 请用 --incident 指定录制窗口；可选："
            + ", ".join(incidents),
            file=sys.stderr,
        )
        return 2

    cases = filter_cases(
        all_cases,
        incident=incident,
        tags=args.tags,
        case_ids=args.case_ids,
        limit=args.limit,
    )
    if not cases:
        print(f"[incident] {incident or 'all'} 没有匹配的用例", file=sys.stderr)
        return 2

    if args.dry_run:
        print(f"[incident] dataset={dataset}")
        print(f"[incident] incident={incident or 'all'} cases={len(cases)}")
        for case in cases:
            print(
                f"  {case.id}: {case.query} "
                f"(root={case.root_cause_service}, fault={case.fault_type})"
            )
        return 0

    # 必须在导入 agent/tools 之前设置：工具层的数据源是进程级单例。
    os.environ["AIOPS_DATA_SOURCE_MODE"] = "replay"
    os.environ["AIOPS_REPLAY_INCIDENT"] = incident
    configure_langsmith()

    from eval.runners.incident_runner import IncidentEvalRunner

    runner = IncidentEvalRunner()
    results: list[IncidentCaseResult] = []
    try:
        for index, case in enumerate(cases, 1):
            print(f"[incident] ({index}/{len(cases)}) {case.id}")
            result = runner.run_case(
                case,
                min_evidence=args.min_evidence,
                min_tool_recall=args.min_tool_recall,
            )
            results.append(result)
            status = "PASS" if result.passed else "FAIL"
            print(
                f"  {status} root={result.root_cause_hit} "
                f"fault={result.fault_type_hit} "
                f"evidence={result.evidence_coverage:.0%} "
                f"tools={result.tool_recall:.0%} "
                f"{result.latency_ms:.0f}ms"
            )
            if result.error:
                print(f"  error: {result.error.splitlines()[0]}")
    except KeyboardInterrupt:
        print("\n[incident] 中断，保存已完成结果")

    aggregates = aggregate_incident_results(
        [result.model_dump(mode="json") for result in results]
    )
    json_path, md_path = write_report(
        _resolve(args.output_dir),
        incident,
        cases[: len(results)],
        results,
        aggregates,
        meta={
            "min_evidence": args.min_evidence,
            "min_tool_recall": args.min_tool_recall,
            "data_source_mode": "replay",
        },
    )
    flush_traces()

    print(
        f"[incident] 通过 {aggregates['passed']}/{aggregates['total']} "
        f"({aggregates['pass_rate']:.1%})；报告：{md_path}"
    )
    if args.fail_under is not None and aggregates["pass_rate"] < args.fail_under:
        print(
            f"[incident] pass_rate {aggregates['pass_rate']:.3f} "
            f"< {args.fail_under:.3f}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
