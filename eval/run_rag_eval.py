"""RAG 评测入口。

用法：
    python -m eval.run_rag_eval --dry-run
    python -m eval.run_rag_eval
    python -m eval.run_rag_eval --limit 5
    python -m eval.run_rag_eval --tags cpu memory
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from eval.reporting import write_rag_report
from eval.schemas import RagCase
from utils.observability import configure_langsmith, flush_traces

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "eval" / "datasets" / "rag_qa.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval" / "results"


def load_cases(path: Path) -> list[RagCase]:
    cases: list[RagCase] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                cases.append(RagCase.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no} 用例格式错误: {exc}") from exc

    ids = [case.id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"用例 id 重复: {', '.join(duplicates)}")
    return cases


def filter_cases(
    cases: list[RagCase],
    tags: list[str] | None,
    limit: int | None,
) -> list[RagCase]:
    selected = cases
    if tags:
        tag_set = set(tags)
        selected = [case for case in selected if tag_set & set(case.tags)]
    if limit is not None:
        selected = selected[:limit]
    return selected


def _resolve(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG 检索与回答评测")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tags", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="只跑召回 + rerank，不调用生成模型（不消耗 LLM token）",
    )
    parser.add_argument(
        "--hybrid-off",
        action="store_true",
        help="关闭混合检索（向量 + BM25），用于 A/B 基线",
    )
    parser.add_argument(
        "--rewrite-off",
        action="store_true",
        help="关闭查询改写（multi-query），用于 A/B 基线",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--fail-under-source-hit",
        type=float,
        default=None,
        help="来源命中率低于该值时返回非零退出码",
    )
    parser.add_argument(
        "--fail-under-recall",
        type=float,
        default=None,
        help="Recall@k 低于该值时返回非零退出码",
    )
    parser.add_argument(
        "--fail-under-mrr",
        type=float,
        default=None,
        help="MRR 低于该值时返回非零退出码",
    )
    parser.add_argument(
        "--fail-under-citation",
        type=float,
        default=None,
        help="引用来源准确率低于该值时返回非零退出码",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset = _resolve(args.dataset)

    try:
        cases = load_cases(dataset)
    except Exception as exc:  # noqa: BLE001
        print(f"[rag-eval] 加载失败: {exc}", file=sys.stderr)
        return 2

    cases = filter_cases(cases, args.tags, args.limit)
    if not cases:
        print("[rag-eval] 没有匹配的用例", file=sys.stderr)
        return 2

    print(f"[rag-eval] dataset={dataset}")
    print(f"[rag-eval] cases={len(cases)}")

    if args.dry_run:
        for case in cases:
            print(f"  - {case.id} [{','.join(case.tags) or '-'}] {case.query}")
        print("[rag-eval] dry-run 完成，未调用模型")
        return 0

    configure_langsmith()

    from utils.config_handler import chroma_conf, rag_conf

    if args.hybrid_off:
        # 在 runner 构造前覆盖内存配置；config/rag.yml 保持原值
        rag_conf["hybrid_enabled"] = False
        print("[rag-eval] 混合检索已关闭（--hybrid-off）")
    if args.rewrite_off:
        rag_conf["query_rewrite_enabled"] = False
        print("[rag-eval] 查询改写已关闭（--rewrite-off）")

    if args.retrieval_only:
        from eval.runners.retrieval_runner import RetrievalEvalRunner

        runner = RetrievalEvalRunner()
        print("[rag-eval] retrieval-only：只跑检索/rerank，不调用生成模型")
    else:
        from eval.runners.rag_runner import RagEvalRunner

        runner = RagEvalRunner()
    results = []
    started_at = datetime.now().isoformat(timespec="seconds")
    interrupted = False

    try:
        for index, case in enumerate(cases, 1):
            result = runner.run_case(case)
            results.append(result)
            source = (
                "-"
                if result.source_hit is None
                else ("HIT" if result.source_hit else "MISS")
            )
            keyword_part = (
                "" if result.retrieval_only
                else f" kw={result.keyword_coverage:.2f}"
            )
            print(
                f"[{index}/{len(cases)}] {case.id} source={source}"
                f"{keyword_part} {result.latency_ms:.0f}ms"
            )
            if result.error:
                print(f"    error: {result.error.strip().splitlines()[0]}")
    except KeyboardInterrupt:
        interrupted = True
        print("\n[rag-eval] 收到中断，保存已完成的结果...", file=sys.stderr)
    finally:
        flush_traces()

    if not results:
        print("[rag-eval] 没有完成任何用例", file=sys.stderr)
        return 130

    metadata = {
        "started_at": started_at,
        "dataset": str(dataset),
        "cases_selected": len(cases),
        "cases_completed": len(results),
        "interrupted": interrupted,
        "retrieval_only": args.retrieval_only,
        "tags": ",".join(args.tags) if args.tags else "all",
        "chat_model": rag_conf.get("chat_model_name"),
        "embedding_model": rag_conf.get("embedding_model_name"),
        "collection": chroma_conf.get("collection_name"),
        "k": chroma_conf.get("k"),
        "chunk_size": chroma_conf.get("chunk_size"),
        "chunk_overlap": chroma_conf.get("chunk_overlap"),
        "rerank_enabled": rag_conf.get("rerank_enabled"),
        "rerank_model": rag_conf.get("rerank_model_name"),
        "rerank_candidates": rag_conf.get("rerank_candidates"),
        "rerank_top_k": rag_conf.get("rerank_top_k"),
        "hybrid_enabled": rag_conf.get("hybrid_enabled"),
        "bm25_candidates": rag_conf.get("bm25_candidates"),
        "hybrid_fuse_top_n": rag_conf.get("hybrid_fuse_top_n"),
        "rrf_k": rag_conf.get("rrf_k"),
        "query_rewrite_enabled": rag_conf.get("query_rewrite_enabled"),
        "query_rewrite_max_queries": rag_conf.get("query_rewrite_max_queries"),
    }
    json_path, md_path, summary = write_rag_report(
        results, _resolve(args.output_dir), metadata
    )

    print("\n[rag-eval] 汇总")
    print(f"  来源命中率: {summary['source_hit_rate']:.2%}" if summary["source_hit_rate"] is not None else "  来源命中率: -")
    print(f"  Recall@k: {summary['recall_at_k']:.2%}" if summary["recall_at_k"] is not None else "  Recall@k: -")
    print(f"  MRR: {summary['mrr']:.3f}" if summary["mrr"] is not None else "  MRR: -")
    print(f"  nDCG@k: {summary['ndcg_at_k']:.3f}" if summary["ndcg_at_k"] is not None else "  nDCG@k: -")
    print(f"  Hit@1: {summary['hit_at_1']:.2%}" if summary["hit_at_1"] is not None else "  Hit@1: -")
    print(f"  关键词覆盖: {summary['keyword_coverage']:.2%}" if summary["keyword_coverage"] is not None else "  关键词覆盖: -")
    print(f"  引用有效率: {summary['citation_validity']:.2%}" if summary["citation_validity"] is not None else "  引用有效率: -")
    print(f"  引用覆盖率: {summary['citation_coverage']:.2%}" if summary["citation_coverage"] is not None else "  引用覆盖率: -")
    print(f"  引用来源准确率: {summary['citation_source_precision']:.2%}" if summary["citation_source_precision"] is not None else "  引用来源准确率: -")
    print(f"  期望来源被引用率: {summary['expected_source_cited_rate']:.2%}" if summary["expected_source_cited_rate"] is not None else "  期望来源被引用率: -")
    print(f"  无引用回答数: {summary['uncited_answers']}")
    if summary["latency_p95_ms"] is not None:
        print(f"  延迟 p95: {summary['latency_p95_ms']:.0f} ms")
    print(f"  报告: {md_path}")
    print(f"  明细: {json_path}")

    if (
        args.fail_under_source_hit is not None
        and summary["source_hit_rate"] is not None
        and summary["source_hit_rate"] < args.fail_under_source_hit
    ):
        print(
            f"[rag-eval] 来源命中率 {summary['source_hit_rate']:.2%} "
            f"低于阈值 {args.fail_under_source_hit:.2%}",
            file=sys.stderr,
        )
        return 1
    if (
        args.fail_under_recall is not None
        and summary["recall_at_k"] is not None
        and summary["recall_at_k"] < args.fail_under_recall
    ):
        print(
            f"[rag-eval] Recall@k {summary['recall_at_k']:.2%} "
            f"低于阈值 {args.fail_under_recall:.2%}",
            file=sys.stderr,
        )
        return 1
    if (
        args.fail_under_mrr is not None
        and summary["mrr"] is not None
        and summary["mrr"] < args.fail_under_mrr
    ):
        print(
            f"[rag-eval] MRR {summary['mrr']:.3f} "
            f"低于阈值 {args.fail_under_mrr:.3f}",
            file=sys.stderr,
        )
        return 1
    if (
        args.fail_under_citation is not None
        and summary["citation_source_precision"] is not None
        and summary["citation_source_precision"] < args.fail_under_citation
    ):
        print(
            f"[rag-eval] 引用来源准确率 "
            f"{summary['citation_source_precision']:.2%} "
            f"低于阈值 {args.fail_under_citation:.2%}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
