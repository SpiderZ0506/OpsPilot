"""Agent 评测入口。

用法：
    python -m eval.run_eval --dry-run
    python -m eval.run_eval
    python -m eval.run_eval --limit 10
    python -m eval.run_eval --tags incident report
    python -m eval.run_eval --case-id inc-001
    python -m eval.run_eval --judge
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from eval.reporting import write_agent_report
from eval.schemas import EvalCase
from utils.observability import configure_langsmith, flush_traces

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "eval" / "datasets" / "golden.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval" / "results"


def load_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                cases.append(EvalCase.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no} 用例格式错误: {exc}") from exc

    ids = [case.id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"用例 id 重复: {', '.join(duplicates)}")
    return cases


def filter_cases(
    cases: list[EvalCase],
    tags: list[str] | None,
    case_ids: list[str] | None,
    limit: int | None,
) -> list[EvalCase]:
    selected = cases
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
    parser = argparse.ArgumentParser(description="AIOps Agent 离线评测")
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="JSONL 评测集路径",
    )
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条")
    parser.add_argument("--tags", nargs="*", default=None, help="按标签过滤")
    parser.add_argument(
        "--case-id",
        action="append",
        default=None,
        dest="case_ids",
        help="只跑指定 case id，可重复",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="额外调用 LLM-as-judge（需要 reference_answer）",
    )
    parser.add_argument(
        "--legacy-agent",
        action="store_true",
        help="强制使用旧单 Agent（router_enabled=False），用于 A/B 对比",
    )
    parser.add_argument(
        "--loop-max-tool-calls",
        type=int,
        default=None,
        help="覆盖 agent_loop.max_tool_calls，用于失败模式的 loop_budget 用例",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只校验并列出用例，不调用模型",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="结果输出目录",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="通过率低于该值时返回非零退出码（例如 0.6）",
    )
    parser.add_argument(
        "--fail-under-router",
        type=float,
        default=None,
        help="Router 通过率低于该值时返回非零退出码（例如 0.8）",
    )
    parser.add_argument(
        "--fail-under-degradation",
        type=float,
        default=None,
        help="失败模式降级说明率低于该值时返回非零退出码（例如 0.9）",
    )
    parser.add_argument(
        "--fail-under-no-fabrication",
        type=float,
        default=None,
        help="失败模式无编造率低于该值时返回非零退出码（例如 0.9）",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset = _resolve(args.dataset)

    try:
        cases = load_cases(dataset)
    except Exception as exc:  # noqa: BLE001
        print(f"[eval] 加载失败: {exc}", file=sys.stderr)
        return 2

    cases = filter_cases(cases, args.tags, args.case_ids, args.limit)
    if not cases:
        print("[eval] 没有匹配的用例", file=sys.stderr)
        return 2

    print(f"[eval] dataset={dataset}")
    print(f"[eval] cases={len(cases)}")

    if args.dry_run:
        for case in cases:
            tags = ",".join(case.tags) or "-"
            print(f"  - {case.id} [{tags}] {case.input}")
        print("[eval] dry-run 完成，未调用模型")
        return 0

    configure_langsmith()

    # 延迟导入，避免 dry-run 时初始化模型/向量库
    from eval.metrics import evaluate_case
    from eval.runners.agent_runner import AgentEvalRunner
    from utils.config_handler import rag_conf

    runner = AgentEvalRunner(
        router_enabled=False if args.legacy_agent else None,
        loop_max_tool_calls=args.loop_max_tool_calls,
    )
    results = []
    started_at = datetime.now().isoformat(timespec="seconds")
    interrupted = False

    try:
        for index, case in enumerate(cases, 1):
            result = runner.run_case(case)
            result.metrics = evaluate_case(case, result, judge=args.judge)
            results.append(result)

            status = "PASS" if result.metrics.get("passed") else "FAIL"
            router_passed = result.metrics.get("router_passed")
            router_status = (
                "-" if router_passed is None else ("R-PASS" if router_passed else "R-FAIL")
            )
            print(
                f"[{index}/{len(cases)}] {case.id} {status} router={router_status} "
                f"intent={result.predicted_intent or '-'} "
                f"action={result.predicted_action or '-'} "
                f"slot={result.metrics.get('slot_accuracy')} "
                f"tool_recall={result.metrics.get('tool_recall', 0):.2f} "
                f"arg={result.metrics.get('arg_accuracy', 0):.2f} "
                f"kw={result.metrics.get('keyword_coverage', 0):.2f} "
                f"{result.latency_ms:.0f}ms"
            )
            if case.failure_mode:
                print(
                    f"    failure_mode={case.failure_mode} "
                    f"degrade={result.metrics.get('degradation_ok')} "
                    f"no_fab={result.metrics.get('no_fabrication')} "
                    f"tool_err={result.metrics.get('tool_error_rate', 0):.2f} "
                    f"loop_guard={result.metrics.get('loop_guard_count', 0)} "
                    f"rounds={result.tool_call_rounds}"
                )
            if result.error:
                first_line = result.error.strip().splitlines()[0]
                print(f"    error: {first_line}")
    except KeyboardInterrupt:
        interrupted = True
        print("\n[eval] 收到中断，保存已完成的结果...", file=sys.stderr)
    finally:
        flush_traces()

    if not results:
        print("[eval] 没有完成任何用例", file=sys.stderr)
        return 130

    metadata = {
        "started_at": started_at,
        "dataset": str(dataset),
        "cases_selected": len(cases),
        "cases_completed": len(results),
        "interrupted": interrupted,
        "tags": ",".join(args.tags) if args.tags else "all",
        "judge": args.judge,
        "legacy_agent": args.legacy_agent,
        "chat_model": rag_conf.get("chat_model_name"),
        "embedding_model": rag_conf.get("embedding_model_name"),
    }
    json_path, md_path, summary = write_agent_report(
        results, _resolve(args.output_dir), metadata
    )

    def _pct(value: float | None) -> str:
        return "-" if value is None else f"{value:.2%}"

    print("\n[eval] 汇总")
    print(f"  通过率: {summary['pass_rate'] * 100:.1f}% "
          f"({summary['passed']}/{summary['cases']})")
    print(
        f"  Router 通过率: {_pct(summary['router_pass_rate'])} "
        f"({summary['router_passed_cases']}/{summary['router_cases']})"
    )
    print(f"  意图准确率（Router）: {_pct(summary['intent_accuracy'])}")
    print(f"  意图准确率（代理）: {_pct(summary['intent_accuracy_proxy'])}")
    print(f"  槽位准确率: {_pct(summary['slot_accuracy'])}")
    print(f"  动作准确率: {_pct(summary['action_accuracy'])}")
    print(f"  澄清准确率: {_pct(summary['clarification_accuracy'])}")
    print(f"  工具召回: {_pct(summary['tool_recall'])}")
    print(f"  参数准确: {_pct(summary['arg_accuracy'])}")
    print(f"  关键词覆盖: {_pct(summary['keyword_coverage'])}")
    if summary.get("failure_mode_cases"):
        print(
            f"  失败模式降级率: {_pct(summary['degradation_rate'])} "
            f"（{summary['failure_mode_cases']} 条）"
        )
        print(f"  失败模式无编造率: {_pct(summary['no_fabrication_rate'])}")
        print(
            f"  工具错误率: {_pct(summary['tool_error_rate'])} "
            f"LoopGuard 拦截率: {_pct(summary['loop_guard_rate'])}"
        )
        print(
            f"  平均工具轮次: "
            f"{summary['tool_call_rounds_avg']:.2f}"
            if summary.get("tool_call_rounds_avg") is not None
            else "  平均工具轮次: -"
        )
    if summary["latency_p95_ms"] is not None:
        print(f"  延迟 p95: {summary['latency_p95_ms']:.0f} ms")
    print(f"  报告: {md_path}")
    print(f"  明细: {json_path}")

    if args.fail_under is not None and summary["pass_rate"] < args.fail_under:
        print(
            f"[eval] 通过率 {summary['pass_rate']:.2%} 低于阈值 {args.fail_under:.2%}",
            file=sys.stderr,
        )
        return 1
    if (
        args.fail_under_router is not None
        and summary["router_pass_rate"] is not None
        and summary["router_pass_rate"] < args.fail_under_router
    ):
        print(
            f"[eval] Router 通过率 {summary['router_pass_rate']:.2%} "
            f"低于阈值 {args.fail_under_router:.2%}",
            file=sys.stderr,
        )
        return 1
    if (
        args.fail_under_degradation is not None
        and summary["degradation_rate"] is not None
        and summary["degradation_rate"] < args.fail_under_degradation
    ):
        print(
            f"[eval] 降级说明率 {summary['degradation_rate']:.2%} "
            f"低于阈值 {args.fail_under_degradation:.2%}",
            file=sys.stderr,
        )
        return 1
    if (
        args.fail_under_no_fabrication is not None
        and summary["no_fabrication_rate"] is not None
        and summary["no_fabrication_rate"] < args.fail_under_no_fabrication
    ):
        print(
            f"[eval] 无编造率 {summary['no_fabrication_rate']:.2%} "
            f"低于阈值 {args.fail_under_no_fabrication:.2%}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
