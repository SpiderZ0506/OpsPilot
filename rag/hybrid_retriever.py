"""混合检索的 BM25 关键词通道与 RRF 融合。

设计要点：
- 索引来源以 Chroma 为准：服务初始化时全量读取已索引 chunk，在内存建 BM25；
  当前语料约 174 个 chunk，构建成本可忽略。文档更新后需重启进程重建。
- 中文用 jieba 分词；英文/数字/错误码（inode、JVM、order-service、cpu_usage）
  用正则整词保留，避免被 jieba 拆散。
- `rank_bm25` / `jieba` 缺失或建索引失败时返回 None，调用方回退纯向量检索，
  与 rerank 的降级策略保持一致。
- BM25 文档对象可能在多次查询间复用，search() 返回 Document 副本，
  避免 rerank 写入的 metadata 串到下一次查询。
"""

from __future__ import annotations

import logging
import re

from langchain_core.documents import Document

from utils.logger_handler import logger

# 英文/数字/错误码整词：cpu_high_usage、order-service、99.9、jvm
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
# jieba 切出来的纯标点/空白 token
_MEANINGLESS_RE = re.compile(r"^[\W_]+$", re.UNICODE)

_STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "中", "对", "为", "上",
    "下", "个", "这", "那", "有", "不", "也", "就", "都", "而", "把", "被",
    "怎么", "如何", "什么", "哪些", "一下", "可以", "需要", "以及", "是否",
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are",
    "with", "by", "at", "as", "be", "this", "that",
}


def _doc_key(doc: Document) -> tuple[str, str, str, str]:
    """同一 chunk 在向量召回和 BM25 召回中应得到相同 key。"""
    metadata = doc.metadata or {}
    return (
        str(metadata.get("source", "")),
        str(metadata.get("section_path", "")),
        str(metadata.get("chunk_index", "")),
        doc.page_content,
    )


class BM25Retriever:
    """内存 BM25 关键词召回。"""

    def __init__(
        self,
        documents: list[Document],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        if not documents:
            raise ValueError("BM25 语料为空")

        import jieba
        from rank_bm25 import BM25Okapi

        if hasattr(jieba, "setLogLevel"):
            jieba.setLogLevel(logging.WARNING)

        self._jieba = jieba
        self.documents = documents
        self._tokenized_corpus = [
            self._tokenize(doc.page_content) for doc in documents
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus, k1=k1, b=b)

    def _tokenize(self, text: str) -> list[str]:
        """英文/数字整词 + 中文 jieba 分词，统一小写。"""
        lowered = (text or "").lower()
        ascii_tokens = [
            token for token in _ASCII_TOKEN_RE.findall(lowered)
            if token not in _STOPWORDS
        ]
        chinese_part = _ASCII_TOKEN_RE.sub(" ", lowered)

        tokens = ascii_tokens
        for token in self._jieba.lcut(chinese_part):
            token = token.strip().lower()
            if not token or token in _STOPWORDS or _MEANINGLESS_RE.match(token):
                continue
            tokens.append(token)
        return tokens

    def search(self, query: str, k: int = 20) -> list[Document]:
        """返回 BM25 得分最高的前 k 个 chunk；无有效 token 时返回空列表。"""
        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results: list[Document] = []
        for index in ranked_indices[: max(1, int(k))]:
            if scores[index] <= 0:
                # BM25Okapi 对完全不重叠的文档给 0 分，直接截断
                break
            source = self.documents[index]
            results.append(
                Document(
                    page_content=source.page_content,
                    metadata=dict(source.metadata or {}),
                )
            )
        return results


def rrf_fuse(
    ranked_lists: list[list[Document]],
    rrf_k: int = 60,
    top_n: int = 20,
) -> list[Document]:
    """Reciprocal Rank Fusion：按排名融合多路召回。

    每个文档得分 = Σ 1 / (rrf_k + rank)，rank 从 1 开始。
    向量距离和 BM25 分数的尺度不可比，所以不直接加权求和。
    """
    fused_scores: dict[tuple, float] = {}
    doc_by_key: dict[tuple, Document] = {}

    for docs in ranked_lists:
        for rank, doc in enumerate(docs, start=1):
            key = _doc_key(doc)
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            doc_by_key.setdefault(key, doc)

    ordered = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    results: list[Document] = []
    for key, score in ordered[: max(1, int(top_n))]:
        doc = doc_by_key[key]
        metadata = dict(doc.metadata or {})
        metadata["rrf_score"] = score
        results.append(
            Document(page_content=doc.page_content, metadata=metadata)
        )
    return results


def build_bm25_retriever(vector_store_service) -> BM25Retriever | None:
    """从 Chroma 读取全部 chunk 构建 BM25；依赖缺失或失败时返回 None。"""
    try:
        raw = vector_store_service.vector_store.get(
            include=["documents", "metadatas"]
        )
        documents = [
            Document(page_content=content, metadata=metadata or {})
            for content, metadata in zip(
                raw.get("documents") or [],
                raw.get("metadatas") or [],
            )
            if content
        ]

        if not documents:
            logger.warning("[bm25] Chroma 中没有可索引文档，混合检索不可用")
            return None

        retriever = BM25Retriever(documents)
        logger.info(f"[bm25] 关键词索引构建完成：{len(documents)} 个 chunk")
        return retriever
    except ImportError as exc:
        logger.warning(
            "[bm25] 缺少依赖（pip install rank_bm25 jieba），"
            f"回退纯向量检索：{exc}"
        )
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"[bm25] 索引构建失败，回退纯向量检索：{type(exc).__name__}: {exc}"
        )
        return None
