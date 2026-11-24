"""CrossEncoder 重排器。

设计要点：
- 惰性加载：只有真正发起 RAG 检索时才加载模型，避免应用启动变慢；
- 可降级：模型下载失败或推理异常时，调用方回退到向量排序；
- 可配置：模型名、device、batch size 都从 config/rag.yml 读取。
"""

from __future__ import annotations

import threading

from langchain_core.documents import Document
from utils.logger_handler import logger

_reranker: "Reranker | None" = None
_load_error: str | None = None
_lock = threading.Lock()


def _score_to_float(score) -> float:
    """兼容 CrossEncoder 返回标量或单元素数组的情况。"""
    if isinstance(score, (list, tuple)):
        return float(score[0])
    try:
        return float(score)
    except TypeError:
        return float(score[0])


class Reranker:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 8):
        # 延迟到实例化时再导入，避免 import rag_service 就加载 torch/模型
        from sentence_transformers import CrossEncoder

        try:
            # 优先读本地缓存，避免首次 RAG 查询等待 HF Hub 元数据请求。
            self.model = CrossEncoder(
                model_name,
                device=device,
                local_files_only=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[rerank] 本地缓存不可用，回退在线加载："
                f"{type(exc).__name__}: {exc}"
            )
            self.model = CrossEncoder(model_name, device=device)
        self.batch_size = batch_size
        self.model_name = model_name

    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_k: int,
    ) -> list[Document]:
        if not docs:
            return []

        pairs = [(query, doc.page_content) for doc in docs]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        ranked = sorted(
            zip(docs, scores),
            key=lambda item: _score_to_float(item[1]),
            reverse=True,
        )

        results: list[Document] = []
        for doc, score in ranked[: max(1, int(top_k))]:
            doc.metadata["rerank_score"] = _score_to_float(score)
            results.append(doc)
        return results


def get_reranker(
    model_name: str,
    device: str = "cpu",
    batch_size: int = 8,
) -> Reranker | None:
    """返回进程级单例；加载失败时返回 None，由调用方降级。"""
    global _reranker, _load_error

    if _reranker is not None:
        return _reranker
    if _load_error is not None:
        return None

    with _lock:
        if _reranker is not None:
            return _reranker
        try:
            logger.info(
                f"[rerank] 加载重排模型：{model_name}（device={device}）"
            )
            _reranker = Reranker(
                model_name=model_name,
                device=device,
                batch_size=batch_size,
            )
            logger.info("[rerank] 重排模型加载成功")
        except Exception as exc:  # noqa: BLE001
            _load_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                f"[rerank] 重排模型加载失败，回退到向量排序：{_load_error}"
            )
            return None
    return _reranker


def reset_reranker() -> None:
    """测试或切换模型时重置单例。"""
    global _reranker, _load_error
    with _lock:
        _reranker = None
        _load_error = None
