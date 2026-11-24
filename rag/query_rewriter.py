"""查询改写（multi-query）。

把多概念问题拆成 1~N 条子查询，与原问题一起多路召回，再由 RRF 融合。

设计要点：
- 原问题始终保留在第一位；改写失败/超时/输出不合法时只回退原查询，
  不影响主链路；
- 解析容忍 ```json 代码块、裸 JSON 数组和行列表；
- 子查询去重、限长，防止模型输出解释文字或重复原句；
- 提示词每次调用时重新读取，修改 `prompts/query_rewrite.txt` 无需重启。
"""

from __future__ import annotations

import json
import re

from langchain_core.prompts import PromptTemplate
from langgraph.constants import TAG_NOSTREAM

from utils.logger_handler import logger

_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)、])\s*")
_MAX_QUERY_CHARS = 200

# 只在问题出现多概念信号时才调用改写，避免单意图问题被同义改写稀释上下文
_MULTI_CONCEPT_MARKERS = (
    "、", "和", "与", "及", "同时", "以及", "对比", "区别", "分别", "还是",
)


def needs_rewrite(query: str) -> bool:
    """问题是否包含多概念/多角度信号。"""
    return any(marker in (query or "") for marker in _MULTI_CONCEPT_MARKERS)


def parse_query_list(text: str, limit: int) -> list[str]:
    """从模型输出中解析子查询列表；无法解析时返回空列表。"""
    if limit <= 0:
        return []

    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    candidates: list[str] = []
    match = _JSON_ARRAY_RE.search(cleaned)
    payload = match.group(0) if match else cleaned
    try:
        data = json.loads(payload)
        if isinstance(data, list):
            candidates = [str(item) for item in data]
    except (json.JSONDecodeError, TypeError):
        candidates = []

    if not candidates:
        # 容忍模型输出多行列表而不是 JSON
        for line in cleaned.splitlines():
            line = _LIST_PREFIX_RE.sub("", line).strip()
            line = line.strip("\"'`,，;；")
            if line and not line.startswith("["):
                candidates.append(line)

    results: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        candidate = " ".join(str(candidate).split()).strip().strip("\"'")
        if not candidate or len(candidate) > _MAX_QUERY_CHARS:
            continue
        key = candidate.lower()
        if key in seen:
            continue
        seen.add(key)
        results.append(candidate)
        if len(results) >= limit:
            break
    return results


class QueryRewriter:
    """带降级的 LLM 查询改写器。"""

    def __init__(self, model, prompt_loader, max_queries: int = 3):
        self.model = model
        self.prompt_loader = prompt_loader
        self.max_queries = max(1, int(max_queries))

    def rewrite(self, query: str) -> list[str]:
        """返回 [原始 query, 子查询...]；失败时只返回原始 query。"""
        query = " ".join((query or "").split()).strip()
        if not query:
            return []
        if self.max_queries <= 1 or not needs_rewrite(query):
            return [query]

        try:
            prompt = PromptTemplate.from_template(self.prompt_loader())
            chain = prompt | self.model
            message = chain.invoke(
                {
                    "question": query,
                    "max_rewrites": self.max_queries - 1,
                },
                config={
                    "run_name": "query_rewrite",
                    "tags": [TAG_NOSTREAM],
                },
            )
            content = getattr(message, "content", message)
            alternatives = parse_query_list(
                str(content),
                limit=self.max_queries - 1,
            )

            queries = [query]
            seen = {query.lower()}
            for alternative in alternatives:
                key = alternative.lower()
                if key in seen:
                    continue
                seen.add(key)
                queries.append(alternative)

            if len(queries) > 1:
                logger.info(f"[query_rewrite] {query!r} -> {queries[1:]!r}")
            return queries
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[query_rewrite] 改写失败，回退原查询："
                f"{type(exc).__name__}: {exc}"
            )
            return [query]
