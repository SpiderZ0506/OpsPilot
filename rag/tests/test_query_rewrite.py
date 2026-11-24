"""查询改写自检：JSON 解析、去重限长、失败回退。

不调用真实模型，不需要 API Key。

运行：
    python -m rag.tests.test_query_rewrite
"""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag.query_rewriter import QueryRewriter, needs_rewrite, parse_query_list


def _fake_model(content: str) -> RunnableLambda:
    return RunnableLambda(lambda _prompt: AIMessage(content=content))


def _prompt_loader() -> str:
    return "问题：{question}，最多 {max_rewrites} 条"


def test_needs_rewrite_gate() -> None:
    assert needs_rewrite("缓存穿透、击穿、雪崩有什么区别")
    assert needs_rewrite("CPU 和内存同时过高应该先看哪个")
    assert needs_rewrite("服务不可用同时 Redis 命中率下降，先查哪个")
    assert not needs_rewrite("CPU 使用率过高怎么排查")
    assert not needs_rewrite("EXPLAIN 重点看哪些字段")


def test_parse_json_code_fence() -> None:
    text = '```json\n["缓存穿透", "缓存击穿"]\n```'
    assert parse_query_list(text, limit=2) == ["缓存穿透", "缓存击穿"]


def test_parse_line_list_fallback() -> None:
    text = "1. 缓存穿透\n2. 缓存击穿\n3. 缓存雪崩"
    assert parse_query_list(text, limit=2) == ["缓存穿透", "缓存击穿"]


def test_parse_dedupes_and_limits() -> None:
    text = '["缓存雪崩", "缓存雪崩", "  缓存击穿  ", "缓存穿透"]'
    assert parse_query_list(text, limit=3) == ["缓存雪崩", "缓存击穿", "缓存穿透"]
    assert parse_query_list(text, limit=0) == []


def test_rewrite_keeps_original_and_dedupes() -> None:
    rewriter = QueryRewriter(
        _fake_model('["缓存穿透", "缓存击穿", "缓存雪崩"]'),
        _prompt_loader,
        max_queries=3,
    )
    assert rewriter.rewrite("缓存穿透、击穿、雪崩") == [
        "缓存穿透、击穿、雪崩",
        "缓存穿透",
        "缓存击穿",
    ]


def test_rewrite_falls_back_on_error() -> None:
    def boom(_prompt):
        raise RuntimeError("model down")

    rewriter = QueryRewriter(RunnableLambda(boom), _prompt_loader, max_queries=3)
    assert rewriter.rewrite("CPU 使用率高怎么排查") == ["CPU 使用率高怎么排查"]


def test_rewrite_disabled_returns_original() -> None:
    rewriter = QueryRewriter(
        _fake_model('["不应被调用"]'),
        _prompt_loader,
        max_queries=1,
    )
    assert rewriter.rewrite("内存告警怎么处理") == ["内存告警怎么处理"]


def test_rewrite_skips_single_intent_without_model_call() -> None:
    def boom(_prompt):
        raise AssertionError("单意图问题不应调用模型")

    rewriter = QueryRewriter(RunnableLambda(boom), _prompt_loader, max_queries=4)
    assert rewriter.rewrite("CPU 使用率过高怎么排查") == ["CPU 使用率过高怎么排查"]


def main() -> None:
    test_needs_rewrite_gate()
    test_parse_json_code_fence()
    test_parse_line_list_fallback()
    test_parse_dedupes_and_limits()
    test_rewrite_keeps_original_and_dedupes()
    test_rewrite_falls_back_on_error()
    test_rewrite_disabled_returns_original()
    test_rewrite_skips_single_intent_without_model_call()
    print("[rag.tests.test_query_rewrite] 8 项自检通过")


if __name__ == "__main__":
    main()
