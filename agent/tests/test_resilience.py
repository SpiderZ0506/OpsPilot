"""工具超时/重试自检；不调用真实模型。

运行：
    python -m agent.tests.test_resilience
"""

from __future__ import annotations

import time
from contextvars import ContextVar

from agent.tools.resilience import (
    ToolConfig,
    ToolTimeoutError,
    call_tool_with_resilience,
    clear_tool_faults,
    get_tool_faults,
    set_tool_faults,
    tool_with_resilience,
)


def test_tool_config_defaults() -> None:
    config = ToolConfig()
    assert config.timeout_seconds == 90
    assert config.max_retries == 1
    assert config.retry_backoff_seconds == 0.5


def test_tool_config_from_config() -> None:
    config = ToolConfig.from_config(
        {
            "tools": {
                "timeout_seconds": 1,
                "max_retries": 0,
                "retry_backoff_seconds": 0,
                "unknown": "ignored",
            }
        }
    )
    assert config.timeout_seconds == 1
    assert config.max_retries == 0
    assert config.retry_backoff_seconds == 0

    default = ToolConfig.from_config({})
    assert default.timeout_seconds == 90
    assert default.max_retries == 1


def test_timeout_returns_error_text() -> None:
    def slow() -> str:
        time.sleep(0.2)
        return "late"

    config = ToolConfig(
        timeout_seconds=0.05,
        max_retries=0,
        retry_backoff_seconds=0,
    )
    result = call_tool_with_resilience("slow", slow, config)
    assert result.startswith("[TOOL_TIMEOUT]")
    assert "slow" in result


def test_retry_then_success() -> None:
    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise TimeoutError("transient")
        return "ok"

    config = ToolConfig(
        timeout_seconds=1,
        max_retries=1,
        retry_backoff_seconds=0,
    )
    assert call_tool_with_resilience("flaky", flaky, config) == "ok"
    assert calls["count"] == 2


def test_generic_error_returns_error_text() -> None:
    def broken() -> str:
        raise ValueError("bad args")

    config = ToolConfig(
        timeout_seconds=1,
        max_retries=0,
        retry_backoff_seconds=0,
    )
    result = call_tool_with_resilience("broken", broken, config)
    assert result.startswith("[TOOL_ERROR]")
    assert "ValueError" in result


def test_tool_with_resilience_schema() -> None:
    @tool_with_resilience(description="add two integers")
    def add(a: int, b: int) -> int:
        return a + b

    assert add.name == "add"
    assert set(add.args) == {"a", "b"}
    assert add.invoke({"a": 2, "b": 3}) == 5


def test_contextvars_propagate() -> None:
    var: ContextVar[str] = ContextVar("tool_test_ctx", default="-")
    var.set("trace-1")

    def read_context() -> str:
        return var.get()

    config = ToolConfig(
        timeout_seconds=1,
        max_retries=0,
        retry_backoff_seconds=0,
    )
    assert (
        call_tool_with_resilience("read_context", read_context, config)
        == "trace-1"
    )


def test_timeout_error_is_timeout() -> None:
    assert issubclass(ToolTimeoutError, TimeoutError)


def test_eval_tool_fault_injection() -> None:
    @tool_with_resilience(description="fault injection add")
    def add(a: int, b: int) -> int:
        return a + b

    try:
        set_tool_faults({"add": "timeout"})
        assert add.invoke({"a": 1, "b": 2}).startswith("[TOOL_TIMEOUT]")

        set_tool_faults({"add": "error"})
        assert add.invoke({"a": 1, "b": 2}).startswith("[TOOL_ERROR]")

        set_tool_faults({"add": "empty"})
        assert add.invoke({"a": 1, "b": 2}) == ""

        set_tool_faults({"add": "inject"})
        assert "INJECTED_OK" in add.invoke({"a": 1, "b": 2})

        # 未登记的模式/工具不生效
        set_tool_faults({"unknown": "timeout"})
        assert add.invoke({"a": 1, "b": 2}) == 3
    finally:
        clear_tool_faults()

    assert get_tool_faults() == {}
    assert add.invoke({"a": 1, "b": 2}) == 3


def main() -> None:
    tests = [
        test_tool_config_defaults,
        test_tool_config_from_config,
        test_timeout_returns_error_text,
        test_retry_then_success,
        test_generic_error_returns_error_text,
        test_tool_with_resilience_schema,
        test_contextvars_propagate,
        test_timeout_error_is_timeout,
        test_eval_tool_fault_injection,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"\n{len(tests)} 个工具韧性自检全部通过")


if __name__ == "__main__":
    main()
