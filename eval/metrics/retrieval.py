"""检索侧指标：来源级 Recall@k、MRR、nDCG@k、Hit@1。

当前 RAG 用例只标注一个期望来源，因此这里把“来源命中”视为二值相关：
- Recall@k：期望来源是否出现在前 k 个结果中；
- MRR：第一个期望来源排名的倒数；
- nDCG@k：单个相关文档、二值增益下的归一化折损累计增益；
- Hit@1：期望来源是否排在第一位。

这些指标只评估“检索有没有把正确文档排上来”，不评估回答是否忠实。
"""

from __future__ import annotations

import math


def _source_matches(source: str, expected: str) -> bool:
    """兼容完整路径与文件名两种写法。"""
    return source == expected or expected in source


def retrieval_metrics(
    retrieved_sources: list[str],
    expected_source: str | None,
) -> dict:
    """计算一条用例的检索指标。

    :param retrieved_sources: 按检索排序返回的来源文件名/路径列表
    :param expected_source: 期望来源；为空表示该用例不限定来源
    """
    k = len(retrieved_sources)
    if not expected_source:
        return {
            "retrieval_k": k,
            "recall_at_k": None,
            "mrr": None,
            "ndcg_at_k": None,
            "hit_at_1": None,
            "first_relevant_rank": None,
        }

    first_rank: int | None = None
    for rank, source in enumerate(retrieved_sources, 1):
        if _source_matches(source, expected_source):
            first_rank = rank
            break

    if first_rank is None:
        return {
            "retrieval_k": k,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
            "hit_at_1": False,
            "first_relevant_rank": None,
        }

    return {
        "retrieval_k": k,
        "recall_at_k": 1.0,
        "mrr": 1.0 / first_rank,
        "ndcg_at_k": 1.0 / math.log2(first_rank + 1),
        "hit_at_1": first_rank == 1,
        "first_relevant_rank": first_rank,
    }
