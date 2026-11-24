"""多轮上下文治理评测入口。

用法：
    python -m eval.run_multi_turn_eval --dry-run
    python -m eval.run_multi_turn_eval
    python -m eval.run_multi_turn_eval --context-off
    python -m eval.run_multi_turn_eval --trigger-tokens 3000 --keep-messages 8
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from agent.context import ContextConfig
from utils.observability import configure_langsmith, flush_traces, new_trace_id

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "eval" / "datasets" / "multi_turn.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval" / "results"


class MultiTurnStep(BaseModel):
    input: str
    expected_intent: str | None = None
    expected_facts: list[str] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)


class MultiTurnCase(BaseModel):
    id: str
    title: str = ""
    tags: list[str] = Field(default_factory=list)
    turns: list[MultiTurnStep]


class StepResult(BaseModel):
    turn_index: int
    input: str
    answer: str = ""
    expected_intent: str | None = None
    predicted_intent: str | None = None
    expected_facts: list[str] = Field(default_factory=list)
    matched_facts: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    forbidden_hits: list[str] = Field(default_factory=list)
    fact_recall: float = 0.0
    intent_correct: bool | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    summary_triggered: bool = False
    summary_present: bool = False
    error: str | None = None
    trace_id: str | None = None

    @property
    def passed(self) -> bool:
        return not self.error and not self.missing_facts and not self.forbidden_hits


class CaseResult(BaseModel):
    case_id: str
    title: str = ""
    tags: list[str] = Field(default_factory=list)
    steps: list[StepResult] = Field(default_factory=list)


def load_cases(path: Path) -> list[MultiTurnCase]:
    cases: list[MultiTurnCase] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                cases.append(MultiTurnCase.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no} 用例格式错误: {exc}") from exc

    ids = [case.id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"用例 id 重复: {', '.join(duplicates)}")
    if not cases:
        raise ValueError(f"评测集为空: {path}")
    for case in cases:
        if not case.turns:
            raise ValueError(f"用例 {case.id} 没有 turns")
        for index, turn in enumerate(case.turns, 1):
            if not turn.input.strip():
                raise ValueError(f"用例 {case.id} 第 {index} 轮 input 为空")
    return cases


def _resolve(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def _normalize(text: Any) -> str:
    return "".join(str(text or "").lower().split())


def _match_facts(
    answer: str,
    expected: list[str],
    forbidden: list[str],
) -> tuple[list[str], list[str], list[str]]:
    normalized = _normalize(answer)
    matched = [fact for fact in expected if _normalize(fact) in normalized]
    missing = [fact for fact in expected if fact not in matched]
    forbidden_hits = [
        fact for fact in forbidden if _normalize(fact) in normalized
    ]
    return matched, missing, forbidden_hits


def _summary_content(messages: list[Any]) -> str | None:
    for message in reversed(messages or []):
        additional = getattr(message, "additional_kwargs", None) or {}
        if additional.get("lc_source") == "summarization":
            content = getattr(message, "content", "")
            return content if isinstance(content, str) else str(content)
    return None


def _run_case(agent: Any, case: MultiTurnCase) -> CaseResult:
    thread_id = f"{case.id}-{uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    results: list[StepResult] = []

    for index, step in enumerate(case.turns, 1):
        trace_id = new_trace_id()
        started = time.perf_counter()
        try:
            before_state = agent.agent.get_state(config)
            before_summary = _summary_content(
                before_state.values.get("messages", [])
            )
            events = list(
                agent.execute_stream_events(
                    step.input,
                    thread_id=thread_id,
                    entrypoint="eval_multi_turn",
                    trace_id=trace_id,
                    user_id="eval",
                    tags=["eval", "multi_turn", *case.tags],
                    metadata={
                        "dataset": "multi_turn",
                        "case_id": case.id,
                        "turn_index": index,
                    },
                )
            )
            latency_ms = (time.perf_counter() - started) * 1000
            final = next(
                (event for event in events if event["type"] == "final"),
                {},
            )
            answer = str(final.get("content", ""))
            usage = final.get("usage") or {}
            state = agent.agent.get_state(config)
            values = state.values if state is not None else {}
            messages = values.get("messages", []) or []
            after_summary = _summary_content(messages)
            predicted_intent = values.get("intent")

            matched, missing, forbidden_hits = _match_facts(
                answer,
                step.expected_facts,
                step.must_not_include,
            )
            fact_recall = (
                len(matched) / len(step.expected_facts)
                if step.expected_facts
                else 1.0
            )
            intent_correct = (
                None
                if not step.expected_intent
                else predicted_intent == step.expected_intent
            )
            results.append(
                StepResult(
                    turn_index=index,
                    input=step.input,
                    answer=answer,
                    expected_intent=step.expected_intent,
                    predicted_intent=predicted_intent,
                    expected_facts=step.expected_facts,
                    matched_facts=matched,
                    missing_facts=missing,
                    forbidden_hits=forbidden_hits,
                    fact_recall=fact_recall,
                    intent_correct=intent_correct,
                    latency_ms=latency_ms,
                    input_tokens=int(usage.get("input_tokens", 0) or 0),
                    output_tokens=int(usage.get("output_tokens", 0) or 0),
                    summary_triggered=bool(
                        after_summary
                        and after_summary != before_summary
                    ),
                    summary_present=bool(after_summary),
                    trace_id=trace_id,
                )
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - started) * 1000
            results.append(
                StepResult(
                    turn_index=index,
                    input=step.input,
                    expected_intent=step.expected_intent,
                    expected_facts=step.expected_facts,
                    latency_ms=latency_ms,
                    error=f"{type(exc).__name__}: {exc}",
                    trace_id=trace_id,
                )
            )
            break

    return CaseResult(
        case_id=case.id,
        title=case.title,
        tags=case.tags,
        steps=results,
    )


def _run(
    args: argparse.Namespace,
    cases: list[MultiTurnCase],
) -> tuple[list[CaseResult], ContextConfig, dict[str, int]]:
    from agent.react_agent import ReactAgent

    base = ContextConfig.from_config()
    updates: dict[str, Any] = {"enabled": not args.context_off}
    if args.trigger_tokens is not None:
        updates["trigger_tokens"] = args.trigger_tokens
    if args.keep_messages is not None:
        updates["keep_messages"] = args.keep_messages
    if args.prompt_budget_tokens is not None:
        updates["prompt_budget_tokens"] = args.prompt_budget_tokens
    context_config = base.model_copy(update=updates)

    results: list[CaseResult] = []
    summary_usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    with tempfile.TemporaryDirectory(prefix="aiops_multi_turn_") as tmp:
        db_path = Path(tmp) / "conversations.db"
        agent = ReactAgent(
            enable_memory=True,
            memory_db_path=str(db_path),
            context_config=context_config,
        )
        try:
            for index, case in enumerate(cases, 1):
                print(
                    f"[multi-turn] case {case.id} "
                    f"({index}/{len(cases)}) turns={len(case.turns)}",
                    flush=True,
                )
                results.append(_run_case(agent, case))
        finally:
            preparer = getattr(agent, "_context_preparer", None)
            if preparer is not None:
                summary_usage = {
                    "calls": int(getattr(preparer, "summary_calls", 0)),
                    "input_tokens": int(
                        getattr(preparer, "summary_input_tokens", 0)
                    ),
                    "output_tokens": int(
                        getattr(preparer, "summary_output_tokens", 0)
                    ),
                }
            agent.close()
            flush_traces()
    return results, context_config, summary_usage


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * p
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[int(index)]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def _avg(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _summarize(results: list[CaseResult]) -> dict[str, Any]:
    steps = [step for case in results for step in case.steps]
    passed = sum(1 for step in steps if step.passed)
    latencies = [step.latency_ms for step in steps if step.latency_ms > 0]
    input_tokens = [step.input_tokens for step in steps if step.input_tokens > 0]
    output_tokens = [step.output_tokens for step in steps if step.output_tokens > 0]
    fact_values = [
        step.fact_recall for step in steps if step.expected_facts
    ]
    intent_values = [
        step.intent_correct
        for step in steps
        if step.intent_correct is not None
    ]
    return {
        "cases": len(results),
        "turns": len(steps),
        "passed_turns": passed,
        "pass_rate": passed / len(steps) if steps else 0.0,
        "fact_recall": _avg(fact_values),
        "intent_accuracy": (
            sum(1 for value in intent_values if value) / len(intent_values)
            if intent_values
            else None
        ),
        "errors": sum(1 for step in steps if step.error),
        "summary_triggered_turns": sum(
            1 for step in steps if step.summary_triggered
        ),
        "summary_present_turns": sum(
            1 for step in steps if step.summary_present
        ),
        "input_tokens_total": sum(step.input_tokens for step in steps),
        "output_tokens_total": sum(step.output_tokens for step in steps),
        "input_tokens_p50": _percentile(input_tokens, 0.5),
        "input_tokens_p95": _percentile(input_tokens, 0.95),
        "latency_p50": _percentile(latencies, 0.5),
        "latency_p95": _percentile(latencies, 0.95),
    }


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _fmt_num(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _md(text: Any, limit: int = 80) -> str:
    value = " ".join(str(text or "").split())
    if len(value) > limit:
        value = value[: limit - 1] + "…"
    return value.replace("|", "\\|")


def _case_summary(result: CaseResult) -> dict[str, Any]:
    steps = result.steps
    passed = sum(1 for step in steps if step.passed)
    fact_values = [step.fact_recall for step in steps if step.expected_facts]
    latencies = [step.latency_ms for step in steps if step.latency_ms > 0]
    return {
        "turns": len(steps),
        "passed_turns": passed,
        "pass_rate": passed / len(steps) if steps else 0.0,
        "fact_recall": _avg(fact_values),
        "input_tokens": sum(step.input_tokens for step in steps),
        "latency_p95": _percentile(latencies, 0.95),
        "summary_triggered_turns": sum(
            1 for step in steps if step.summary_triggered
        ),
        "errors": sum(1 for step in steps if step.error),
    }


def _write_report(
    results: list[CaseResult],
    summary: dict[str, Any],
    context_config: ContextConfig,
    summary_usage: dict[str, int],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "ctx-on" if context_config.enabled else "ctx-off"
    json_path = output_dir / f"multi_turn_eval_{timestamp}_{suffix}.json"
    md_path = output_dir / f"multi_turn_eval_{timestamp}_{suffix}.md"

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "context": context_config.model_dump(),
        "summary": summary,
        "summary_usage": summary_usage,
        "cases": [
            {
                **case.model_dump(),
                "summary": _case_summary(case),
            }
            for case in results
        ],
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 多轮上下文治理评测",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- context.enabled：{context_config.enabled}",
        f"- trigger_tokens：{context_config.trigger_tokens}",
        f"- keep_messages：{context_config.keep_messages}",
        f"- prompt_budget_tokens：{context_config.prompt_budget_tokens}",
        f"- 用例数：{summary['cases']}",
        f"- 轮数：{summary['turns']}",
        f"- 轮次通过率：{_fmt_pct(summary['pass_rate'])}"
        f"（{summary['passed_turns']}/{summary['turns']}）",
        f"- 事实召回率：{_fmt_pct(summary['fact_recall'])}",
        f"- 意图准确率：{_fmt_pct(summary['intent_accuracy'])}",
        f"- 执行异常：{summary['errors']}",
        f"- 摘要触发轮数：{summary['summary_triggered_turns']}",
        f"- 输入 tokens 合计：{summary['input_tokens_total']}",
        f"- 摘要调用次数：{summary_usage.get('calls', 0)}",
        f"- 摘要输入/输出 tokens："
        f"{summary_usage.get('input_tokens', 0)} / "
        f"{summary_usage.get('output_tokens', 0)}",
        f"- 主链路 + 摘要输入 tokens："
        f"{summary['input_tokens_total'] + summary_usage.get('input_tokens', 0)}",
        f"- 输入 tokens p50/p95：{_fmt_num(summary['input_tokens_p50'])} / "
        f"{_fmt_num(summary['input_tokens_p95'])}",
        f"- 延迟 p50/p95：{_fmt_num(summary['latency_p50'])} ms / "
        f"{_fmt_num(summary['latency_p95'])} ms",
        "",
        "> `输入 tokens` 只统计主链路模型调用；摘要调用成本单独列在 `摘要输入/输出 tokens`，"
        "并给出两者相加的 `主链路 + 摘要输入 tokens`。",
        "",
        "## 分用例",
        "",
        "| case | 轮数 | 通过率 | 事实召回 | 输入 tokens | p95 延迟 | 摘要轮数 | 异常 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in results:
        stats = _case_summary(case)
        lines.append(
            f"| {case.case_id} | {stats['turns']} | "
            f"{_fmt_pct(stats['pass_rate'])} | "
            f"{_fmt_pct(stats['fact_recall'])} | "
            f"{stats['input_tokens']} | "
            f"{_fmt_num(stats['latency_p95'])} ms | "
            f"{stats['summary_triggered_turns']} | {stats['errors']} |"
        )

    lines.extend(
        [
            "",
            "## 逐轮明细",
            "",
            "| case | # | 输入 | 意图（期望/预测） | 事实召回 | 缺失事实 | tokens | 延迟 | 摘要触发 |",
            "|---|---:|---|---|---:|---|---:|---:|---:|",
        ]
    )
    for case in results:
        for step in case.steps:
            intent = (
                f"{step.expected_intent or '-'} / {step.predicted_intent or '-'}"
            )
            lines.append(
                f"| {case.case_id} | {step.turn_index} | "
                f"{_md(step.input, 40)} | {_md(intent, 40)} | "
                f"{_fmt_pct(step.fact_recall)} | "
                f"{_md(', '.join(step.missing_facts), 40) or '-'} | "
                f"{step.input_tokens} | {_fmt_num(step.latency_ms)} ms | "
                f"{'是' if step.summary_triggered else '否'} |"
            )
            if step.error:
                lines.append(
                    f"| {case.case_id} | {step.turn_index} | "
                    f"错误：{_md(step.error, 80)} |  |  |  |  |  |  |"
                )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AIOps 多轮上下文治理评测",
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="多轮 JSONL 评测集路径",
    )
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 个对话")
    parser.add_argument(
        "--context-off",
        action="store_true",
        help="关闭上下文治理，跑全量历史基线",
    )
    parser.add_argument(
        "--trigger-tokens",
        type=int,
        default=None,
        help="覆盖 context.trigger_tokens（评测可设 3000 强制触发摘要）",
    )
    parser.add_argument(
        "--keep-messages",
        type=int,
        default=None,
        help="覆盖 context.keep_messages",
    )
    parser.add_argument(
        "--prompt-budget-tokens",
        type=int,
        default=None,
        help="覆盖 context.prompt_budget_tokens（单轮 prompt 裁剪预算）",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="报告输出目录",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只校验数据集，不调用模型",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset = _resolve(args.dataset)
    try:
        cases = load_cases(dataset)
    except Exception as exc:  # noqa: BLE001
        print(f"[multi-turn] 数据集校验失败: {exc}")
        return 1

    if args.limit is not None:
        cases = cases[: args.limit]

    if args.dry_run:
        print(f"[multi-turn] dataset={dataset}")
        print(
            f"[multi-turn] cases={len(cases)} "
            f"turns={sum(len(case.turns) for case in cases)}"
        )
        for case in cases:
            print(
                f"  - {case.id} [{len(case.turns)} turns] "
                f"{case.title or case.tags}"
            )
        print("[multi-turn] dry-run 完成，未调用模型")
        return 0

    configure_langsmith()
    started = time.perf_counter()
    try:
        results, context_config, summary_usage = _run(args, cases)
    except Exception as exc:  # noqa: BLE001
        print(f"[multi-turn] 评测失败: {type(exc).__name__}: {exc}")
        return 1

    summary = _summarize(results)
    md_path, json_path = _write_report(
        results,
        summary,
        context_config,
        summary_usage,
        _resolve(args.output_dir),
    )
    elapsed = time.perf_counter() - started
    print(
        f"[multi-turn] context_enabled={context_config.enabled} "
        f"trigger={context_config.trigger_tokens} "
        f"keep={context_config.keep_messages}"
    )
    print(
        f"[multi-turn] turns={summary['turns']} "
        f"pass={_fmt_pct(summary['pass_rate'])} "
        f"fact_recall={_fmt_pct(summary['fact_recall'])} "
        f"intent={_fmt_pct(summary['intent_accuracy'])} "
        f"summary_turns={summary['summary_triggered_turns']} "
        f"summary_calls={summary_usage.get('calls', 0)} "
        f"summary_input_tokens={summary_usage.get('input_tokens', 0)} "
        f"errors={summary['errors']}"
    )
    print(f"[multi-turn] 耗时 {elapsed:.1f}s")
    print(f"[multi-turn] 报告：{md_path}")
    print(f"[multi-turn] JSON：{json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
