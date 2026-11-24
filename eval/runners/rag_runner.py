"""RAG 用例运行器：检索文档 + 生成回答。"""

from __future__ import annotations

import contextlib
import io
import os
import time
import traceback

from eval.metrics.answer import keyword_metrics
from eval.metrics.citation import citation_metrics
from eval.metrics.retrieval import retrieval_metrics
from eval.schemas import RagCase, RagCaseResult
from utils.observability import build_trace_config, new_trace_id
from utils.trace_context import trace_context


def _source_name(metadata: dict) -> str:
    source = (
        metadata.get("source")
        or metadata.get("file_path")
        or metadata.get("path")
        or ""
    )
    return os.path.basename(str(source))


class RagEvalRunner:
    def __init__(self) -> None:
        from rag.rag_service import RagSummarizeService

        self.service = RagSummarizeService()

    def run_case(self, case: RagCase) -> RagCaseResult:
        started = time.perf_counter()
        trace_id = new_trace_id()
        config = build_trace_config(
            trace_id=trace_id,
            run_name=f"rag-eval:{case.id}",
            entrypoint="eval",
            tags=["eval", "rag", *case.tags],
            metadata={
                "case_id": case.id,
                "dataset": "rag_qa",
            },
            conversation_id=None,
            user_id="eval",
            memory_enabled=False,
        )
        try:
            # rag_summarize_with_docs 内部会打印完整 prompt，评测时屏蔽掉
            with trace_context(trace_id, "eval", user_id="eval"):
                with contextlib.redirect_stdout(io.StringIO()):
                    answer, docs = self.service.rag_summarize_with_docs(
                        case.query,
                        config=config,
                    )
            sources = [_source_name(doc.metadata or {}) for doc in docs]

            latency_ms = (time.perf_counter() - started) * 1000
            answer_m = keyword_metrics(
                answer,
                case.must_include,
                case.must_include_any,
                case.must_not_include,
            )
            retrieval_m = retrieval_metrics(sources, case.expected_source)
            citation_m = citation_metrics(
                answer,
                sources,
                case.expected_source,
            )
            source_hit = (
                None
                if case.expected_source is None
                else retrieval_m["recall_at_k"] == 1.0
            )

            return RagCaseResult(
                case_id=case.id,
                query=case.query,
                tags=case.tags,
                answer=answer,
                expected_source=case.expected_source,
                retrieved_sources=sources,
                source_hit=source_hit,
                retrieval_k=retrieval_m["retrieval_k"],
                recall_at_k=retrieval_m["recall_at_k"],
                mrr=retrieval_m["mrr"],
                ndcg_at_k=retrieval_m["ndcg_at_k"],
                hit_at_1=retrieval_m["hit_at_1"],
                first_relevant_rank=retrieval_m["first_relevant_rank"],
                keyword_coverage=answer_m["keyword_coverage"],
                matched_keywords=answer_m["matched_keywords"],
                missing_keywords=answer_m["missing_keywords"],
                citation_count=citation_m["citation_count"],
                distinct_citations=citation_m["distinct_citations"],
                citation_validity=citation_m["citation_validity"],
                citation_coverage=citation_m["citation_coverage"],
                citation_source_precision=citation_m["citation_source_precision"],
                expected_source_cited=citation_m["expected_source_cited"],
                latency_ms=latency_ms,
                trace_id=trace_id,
                metrics={**answer_m, **retrieval_m, **citation_m},
            )
        except Exception as exc:  # noqa: BLE001
            return RagCaseResult(
                case_id=case.id,
                query=case.query,
                tags=case.tags,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}",
                trace_id=trace_id,
            )
