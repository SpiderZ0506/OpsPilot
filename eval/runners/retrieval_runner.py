"""RAG 检索评测：只跑向量召回 + rerank，不调用生成模型。

用于在不消耗 LLM token 的情况下建立检索 baseline：
- Recall@k：期望来源是否在前 k 个结果中；
- MRR / nDCG@k / Hit@1：正确来源的排名质量。
"""

from __future__ import annotations

import time
import traceback

from eval.metrics.retrieval import retrieval_metrics
from eval.runners.rag_runner import _source_name
from eval.schemas import RagCase, RagCaseResult


class RetrievalEvalRunner:
    def __init__(self) -> None:
        from rag.rag_service import RagSummarizeService

        self.service = RagSummarizeService()

    def run_case(self, case: RagCase) -> RagCaseResult:
        started = time.perf_counter()
        try:
            docs = self.service.retriever_docs(case.query)
            sources = [_source_name(doc.metadata or {}) for doc in docs]
            metrics = retrieval_metrics(sources, case.expected_source)
            source_hit = (
                None
                if case.expected_source is None
                else metrics["recall_at_k"] == 1.0
            )
            return RagCaseResult(
                case_id=case.id,
                query=case.query,
                tags=case.tags,
                expected_source=case.expected_source,
                retrieved_sources=sources,
                source_hit=source_hit,
                retrieval_k=metrics["retrieval_k"],
                recall_at_k=metrics["recall_at_k"],
                mrr=metrics["mrr"],
                ndcg_at_k=metrics["ndcg_at_k"],
                hit_at_1=metrics["hit_at_1"],
                first_relevant_rank=metrics["first_relevant_rank"],
                latency_ms=(time.perf_counter() - started) * 1000,
                retrieval_only=True,
                metrics={**metrics, "retrieval_only": True},
            )
        except Exception as exc:  # noqa: BLE001
            return RagCaseResult(
                case_id=case.id,
                query=case.query,
                tags=case.tags,
                expected_source=case.expected_source,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}",
                retrieval_only=True,
            )
