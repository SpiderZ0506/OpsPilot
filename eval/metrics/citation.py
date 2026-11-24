"""答案引用指标：引用有效性、段落级覆盖率、引用来源准确率。

约定：RAG 上下文中的第 N 条参考资料对应 ``sources[N-1]``；回答里的
``[N]`` / ``【N】`` / ``【参考资料N】`` 都视为引用标记。指标是确定性
代理，不做语义判断，最终仍需结合人工抽检或 LLM-as-judge。
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_CITATION_RE = re.compile(r"[\[【]\s*(?:参考资料)?\s*(\d+)\s*[\]】]")
_TRAILING_SOURCES_RE = re.compile(r"\n\s*参考资料\s*[:：].*$", re.DOTALL)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)、])\s+")
_BLOCK_SPLIT_RE = re.compile(r"\n\s*\n")
_CONTENT_RE = re.compile(r"[一-鿿A-Za-z0-9]")


def _content_blocks(answer: str) -> list[str]:
    """把回答切成用于统计引用覆盖的段落。

    以空行分段，去掉标题、表格分隔线、列表符号和模型自行追加的
    “参考资料：”块；只有冒号的引导句（如“排查步骤如下：”）不计入，
    避免它拉低覆盖率。
    """
    text = _TRAILING_SOURCES_RE.sub("", answer or "")
    blocks: list[str] = []
    for raw_block in _BLOCK_SPLIT_RE.split(text):
        lines: list[str] = []
        for line in raw_block.splitlines():
            if not line.strip():
                continue
            if _HEADING_RE.match(line) or _TABLE_SEPARATOR_RE.match(line):
                continue
            lines.append(_BULLET_RE.sub("", line).strip())
        block = " ".join(line for line in lines if line).strip()
        if len(_CONTENT_RE.findall(block)) < 8:
            continue
        if not _CITATION_RE.search(block) and block.endswith(("：", ":")):
            continue
        blocks.append(block)
    return blocks


def citation_metrics(
    answer: str,
    sources: Sequence[str],
    expected_source: str | None = None,
) -> dict:
    """计算一条回答的引用指标。

    - ``citation_validity``：有效引用编号 / 去重引用编号；引用不在
      1..len(sources) 范围内即为无效。
    - ``citation_coverage``：含引用的段落 / 全部内容段落，段落级代理。
    - ``citation_source_precision``：被引来源中等于 ``expected_source``
      的比例（仅在有期望来源且有引用时计算）。
    - ``expected_source_cited``：是否至少有一个引用指向期望来源。
    """
    text = _TRAILING_SOURCES_RE.sub("", answer or "")
    indices = [int(match) for match in _CITATION_RE.findall(text)]
    distinct = sorted(set(indices))
    valid = [index for index in distinct if 1 <= index <= len(sources)]
    invalid = [index for index in distinct if not (1 <= index <= len(sources))]

    blocks = _content_blocks(text)
    cited_blocks = [block for block in blocks if _CITATION_RE.search(block)]

    validity = len(valid) / len(distinct) if distinct else None
    coverage = len(cited_blocks) / len(blocks) if blocks else None

    cited_sources = sorted({sources[index - 1] for index in valid})
    source_precision = None
    expected_source_cited = None
    if expected_source and cited_sources:
        matched = [source for source in cited_sources if source == expected_source]
        source_precision = len(matched) / len(cited_sources)
        expected_source_cited = bool(matched)

    return {
        "citation_count": len(indices),
        "distinct_citations": distinct,
        "invalid_citations": invalid,
        "citation_validity": validity,
        "citation_coverage": coverage,
        "citation_source_precision": source_precision,
        "expected_source_cited": expected_source_cited,
        "cited_sources": cited_sources,
        "cited_blocks": len(cited_blocks),
        "total_blocks": len(blocks),
        "uncited": len(indices) == 0,
    }
