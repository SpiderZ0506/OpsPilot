"""
总结服务类：用户提问，搜索参考资料，将提问和参考资料提交给模型，让模型总结回复。

检索链路：
    查询改写（query_rewrite_enabled）：原问题 + 1~2 条子查询
    → 每条查询做向量召回 top-N + BM25 关键词召回 top-M（hybrid_enabled）
    → RRF 融合候选（hybrid_fuse_top_n）
    → CrossEncoder rerank（对原始问题打分）
    → 取 top-k
    → 带来源编号组装上下文
    → 生成回答并附带参考资料列表

降级：BM25 依赖缺失/索引构建失败时回退纯向量召回；rerank 不可用时回退
融合后的排序。两个开关都在 config/rag.yml。
"""

# 在 LangChain 之前初始化 LangSmith tracing。
from utils.observability import configure_langsmith

configure_langsmith()

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from model.factory import chat_model
from rag.hybrid_retriever import build_bm25_retriever, rrf_fuse
from rag.query_rewriter import QueryRewriter
from rag.reranker import get_reranker
from rag.vector_store import VectorStoreService
from utils.config_handler import chroma_conf, rag_conf
from utils.logger_handler import logger
from utils.prompt_loader import load_query_rewrite_prompt, load_rag_prompts
from langchain_core.prompts import PromptTemplate


def _as_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"", "false", "0", "no", "off"}
    return bool(value)


def print_prompt(prompt):
    print("=" * 20)
    print(prompt.to_string())
    print("=" * 20)
    return prompt


class RagSummarizeService(object):
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        self.prompt_text = load_rag_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = chat_model
        self.chain = self._init_chain()

        # rerank 配置；模型加载失败时自动回退到向量排序
        self.rerank_enabled = _as_bool(rag_conf.get("rerank_enabled"), True)
        self.rerank_model_name = str(
            rag_conf.get("rerank_model_name") or "BAAI/bge-reranker-base"
        )
        self.rerank_candidates = int(rag_conf.get("rerank_candidates") or 20)
        self.rerank_top_k = int(
            rag_conf.get("rerank_top_k") or chroma_conf.get("k") or 3
        )
        self.rerank_device = str(rag_conf.get("rerank_device") or "cpu")
        self.rerank_batch_size = int(rag_conf.get("rerank_batch_size") or 8)

        # 混合检索配置：BM25 索引在初始化时从 Chroma 全量构建一次
        self.hybrid_enabled = _as_bool(rag_conf.get("hybrid_enabled"), True)
        self.bm25_candidates = int(
            rag_conf.get("bm25_candidates") or self.rerank_candidates
        )
        self.hybrid_fuse_top_n = int(
            rag_conf.get("hybrid_fuse_top_n") or self.rerank_candidates
        )
        self.rrf_k = int(rag_conf.get("rrf_k") or 60)
        self.bm25_retriever = (
            build_bm25_retriever(self.vector_store)
            if self.hybrid_enabled
            else None
        )
        if self.hybrid_enabled and self.bm25_retriever is None:
            logger.warning("[rag] 混合检索不可用，回退纯向量召回")

        # 查询改写配置：LLM 多查询，失败时只回退原查询
        self.query_rewrite_enabled = _as_bool(
            rag_conf.get("query_rewrite_enabled"), True
        )
        self.query_rewrite_max_queries = int(
            rag_conf.get("query_rewrite_max_queries") or 4
        )
        self.query_rewriter = None
        if self.query_rewrite_enabled and self.query_rewrite_max_queries > 1:
            self.query_rewriter = QueryRewriter(
                self.model,
                load_query_rewrite_prompt,
                max_queries=self.query_rewrite_max_queries,
            )

    def _init_chain(self):
        chain = self.prompt_template | print_prompt | self.model | StrOutputParser()
        return chain

    @property
    def hybrid_available(self) -> bool:
        return self.hybrid_enabled and self.bm25_retriever is not None

    def _rewrite_queries(self, query: str) -> list[str]:
        if self.query_rewriter is None:
            return [query]
        return self.query_rewriter.rewrite(query)

    def _recall_candidates(self, query: str) -> list[Document]:
        """原查询 + 改写子查询多路召回，统一 RRF 融合。"""
        queries = self._rewrite_queries(query)
        ranked_lists: list[list[Document]] = []

        for sub_query in queries:
            vector_docs = self.vector_store.similarity_search(
                sub_query,
                k=self.rerank_candidates,
            )
            if vector_docs:
                ranked_lists.append(vector_docs)

            if not self.hybrid_available:
                continue
            bm25_docs = self.bm25_retriever.search(
                sub_query,
                k=self.bm25_candidates,
            )
            if bm25_docs:
                ranked_lists.append(bm25_docs)

        if not ranked_lists:
            return []
        if len(ranked_lists) == 1:
            return ranked_lists[0]

        fused = rrf_fuse(
            ranked_lists,
            rrf_k=self.rrf_k,
            top_n=self.hybrid_fuse_top_n,
        )
        logger.info(
            f"[rag] 多路召回 queries={len(queries)} "
            f"lists={len(ranked_lists)} fused={len(fused)}"
        )
        return fused

    def retriever_docs(self, query: str) -> list[Document]:
        """检索并重排，返回最终 top-k 文档。"""
        # 保留 legacy 行为：rerank 与 hybrid 都关闭时直接走向量 retriever
        if not self.rerank_enabled and not self.hybrid_available:
            return self.retriever.invoke(query)

        candidates = self._recall_candidates(query)
        if not candidates:
            return []

        if not self.rerank_enabled:
            return candidates[: self.rerank_top_k]

        reranker = get_reranker(
            self.rerank_model_name,
            device=self.rerank_device,
            batch_size=self.rerank_batch_size,
        )
        if reranker is None:
            logger.warning(
                f"[rag] rerank 不可用，回退到向量排序 top_k={self.rerank_top_k}"
            )
            return candidates[: self.rerank_top_k]

        try:
            return reranker.rerank(
                query,
                candidates,
                top_k=self.rerank_top_k,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[rag] rerank 推理失败，回退到向量排序：{exc}")
            return candidates[: self.rerank_top_k]

    @staticmethod
    def _doc_identity(doc: Document) -> tuple[str, str, str]:
        metadata = doc.metadata or {}
        source = str(metadata.get("source", ""))
        title = metadata.get("title") or (
            Path(source).stem if source else "未知文档"
        )
        section = metadata.get("section_path") or "正文"
        file_name = Path(source).name if source else "-"
        return str(title), str(section), file_name

    def _format_context(
        self,
        docs: list[Document],
    ) -> tuple[str, list[dict]]:
        """组装带编号的参考资料，并汇总去重后的来源列表。"""
        lines: list[str] = []
        source_map: dict[tuple[str, str, str], dict] = {}

        for index, doc in enumerate(docs, 1):
            title, section, file_name = self._doc_identity(doc)
            lines.append(f"【参考资料{index}】\n{doc.page_content}")

            key = (title, section, file_name)
            entry = source_map.setdefault(
                key,
                {
                    "indices": [],
                    "title": title,
                    "section": section,
                    "file": file_name,
                },
            )
            entry["indices"].append(index)

        return "\n\n".join(lines), list(source_map.values())

    @staticmethod
    def _format_sources(sources: list[dict]) -> str:
        if not sources:
            return ""
        lines = ["", "参考资料："]
        for source in sources:
            indices = "、".join(f"[{index}]" for index in source["indices"])
            lines.append(
                f"{indices} {source['title']} / {source['section']}"
                f"（{source['file']}）"
            )
        return "\n".join(lines)

    def _retrieve_and_format(
        self,
        query: str,
    ) -> tuple[list[Document], str, list[dict]]:
        docs = self.retriever_docs(query)
        context, sources = self._format_context(docs)
        return docs, context, sources

    def rag_summarize_with_docs(
        self,
        query: str,
        config: dict | None = None,
    ) -> tuple[str, list[Document]]:
        """检索 + 生成，返回“原始模型回答”和检索文档。

        评测使用本方法，便于把关键词覆盖和引用块分开统计。
        """
        docs, context, _ = self._retrieve_and_format(query)
        answer = self.chain.invoke(
            {
                "input": query,
                "context": context,
            },
            config=config,
        )
        return answer, docs

    def rag_summarize_with_sources(
        self,
        query: str,
        config: dict | None = None,
    ) -> tuple[str, list[Document], list[dict]]:
        """检索 + 生成，并在回答末尾附加去重后的参考资料列表。"""
        docs, context, sources = self._retrieve_and_format(query)
        answer = self.chain.invoke(
            {
                "input": query,
                "context": context,
            },
            config=config,
        )
        return answer.rstrip() + self._format_sources(sources), docs, sources

    def rag_summarize(self, query: str, config: dict | None = None) -> str:
        answer, _, _ = self.rag_summarize_with_sources(query, config=config)
        return answer


if __name__ == '__main__':
    rag = RagSummarizeService()
    print(rag.rag_summarize("CPU 使用率过高怎么排查"))
