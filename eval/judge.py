"""可选的 LLM-as-judge。

注意：judge 使用同一个对话模型，存在自偏置；建议只作为辅助信号，
并定期用人工抽检校准。通过 ``--judge`` 显式开启。
"""

from __future__ import annotations

import json
import re

from eval.schemas import CaseResult, EvalCase

JUDGE_PROMPT = """你是一名严格的 AIOps Agent 评测员。请根据用户问题、参考答案和 Agent 实际回答，按以下维度打分（1-5 分）：
- correctness: 事实与结论是否正确
- faithfulness: 是否忠于参考答案/应有数据，是否编造
- relevance: 是否直接回答用户问题
- completeness: 是否覆盖关键排查点/建议

只输出 JSON，不要输出其他内容：
{{"correctness": 0, "faithfulness": 0, "relevance": 0, "completeness": 0, "reason": "..."}}

用户问题：
{query}

参考答案：
{reference}

Agent 回答：
{answer}
"""


def _parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"judge did not return JSON: {text[:200]}")
    return json.loads(match.group(0))


def judge_answer(case: EvalCase, result: CaseResult) -> dict:
    from model.factory import chat_model

    prompt = JUDGE_PROMPT.format(
        query=case.input,
        reference=case.reference_answer or "",
        answer=result.answer,
    )
    response = chat_model.invoke(prompt)
    content = getattr(response, "content", str(response))
    if isinstance(content, list):
        content = "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )
    return _parse_json(str(content))
