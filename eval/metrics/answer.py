"""答案的确定性检查：关键词覆盖、禁止词。"""

from __future__ import annotations

from collections.abc import Iterable


def _norm(value: str) -> str:
    return str(value).strip().lower()


def keyword_metrics(
    answer: str,
    must_include: Iterable[str],
    must_include_any: Iterable[Iterable[str]],
    must_not_include: Iterable[str],
) -> dict:
    text = _norm(answer or "")
    required = list(must_include)
    any_groups = [list(group) for group in must_include_any]
    forbidden = list(must_not_include)

    matched = [keyword for keyword in required if _norm(keyword) in text]
    missing = [keyword for keyword in required if _norm(keyword) not in text]

    any_checks: list[dict] = []
    for group in any_groups:
        hits = [keyword for keyword in group if _norm(keyword) in text]
        any_checks.append({"group": group, "matched": bool(hits), "hits": hits})

    total = len(required) + len(any_groups)
    satisfied = len(matched) + sum(1 for check in any_checks if check["matched"])
    coverage = satisfied / total if total else 1.0

    forbidden_hits = [keyword for keyword in forbidden if _norm(keyword) in text]

    return {
        "keyword_coverage": coverage,
        "matched_keywords": matched,
        "missing_keywords": missing,
        "any_checks": any_checks,
        "forbidden_hits": forbidden_hits,
        "forbidden_hit": bool(forbidden_hits),
    }
