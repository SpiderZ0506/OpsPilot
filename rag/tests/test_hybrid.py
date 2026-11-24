"""混合检索自检：分词、BM25 召回、RRF 融合。

不加载嵌入模型/聊天模型，不需要 API Key。

运行：
    python -m rag.tests.test_hybrid
"""

from langchain_core.documents import Document

from rag.hybrid_retriever import BM25Retriever, rrf_fuse


def _doc(
    text: str,
    section: str = "正文",
    source: str = "data/demo.txt",
    chunk_index: int = 0,
) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "section_path": section,
            "chunk_index": chunk_index,
        },
    )


def test_tokenize_keeps_ascii_terms() -> None:
    retriever = BM25Retriever([_doc("占位内容")])
    tokens = retriever._tokenize(
        "CPU 高时检查 order-service 的 inode 和 cpu_high_usage"
    )
    for expected in ("cpu", "order-service", "inode", "cpu_high_usage"):
        assert expected in tokens, f"缺少 token: {expected}"


def test_bm25_ranks_keyword_match_first() -> None:
    disk_doc = _doc("磁盘 inode 耗尽，删除无用小文件", section="disk")
    docs = [
        _doc("Redis 缓存命中率下降，检查缓存击穿", section="redis"),
        disk_doc,
        _doc("CPU 使用率过高，检查线程", section="cpu"),
    ]
    retriever = BM25Retriever(docs)

    results = retriever.search("inode 耗尽", k=2)
    assert results, "BM25 应召回 inode 相关 chunk"
    assert results[0].metadata["section_path"] == "disk"

    # search() 返回副本，rerank 写入的 metadata 不能污染索引内文档
    results[0].metadata["rerank_score"] = 1.0
    assert "rerank_score" not in disk_doc.metadata


def test_bm25_filters_no_overlap() -> None:
    retriever = BM25Retriever([_doc("Redis 缓存命中率下降")])
    assert retriever.search("完全无关的术语", k=5) == []


def test_rrf_fuses_and_dedupes() -> None:
    shared = _doc("shared chunk", section="shared")
    vector_only = _doc("vector only", section="vector")
    bm25_only = _doc("bm25 only", section="bm25")

    fused = rrf_fuse(
        [[shared, vector_only], [shared, bm25_only]],
        rrf_k=60,
        top_n=3,
    )

    assert len(fused) == 3, "重复文档应被去重"
    assert fused[0].metadata["section_path"] == "shared", "两路都命中的文档应排第一"
    assert all("rrf_score" in doc.metadata for doc in fused)


def main() -> None:
    test_tokenize_keeps_ascii_terms()
    test_bm25_ranks_keyword_match_first()
    test_bm25_filters_no_overlap()
    test_rrf_fuses_and_dedupes()
    print("[rag.tests.test_hybrid] 4 项自检通过")


if __name__ == "__main__":
    main()
