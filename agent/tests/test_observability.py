"""LangSmith 配置自检。

兼容两种运行方式：
    python -m agent.tests.test_observability
    pytest agent/tests/test_observability.py
"""

from __future__ import annotations

import os

from utils import observability as obs

_LANGSMITH_ENV_KEYS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_PROJECT",
    "LANGSMITH_ENDPOINT",
    "LANGCHAIN_ENDPOINT",
    "LANGSMITH_WORKSPACE_ID",
    "LANGSMITH_TRACING_SAMPLING_RATE",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_HANDLER",
)


def _snapshot_env() -> dict[str, str | None]:
    return {key: os.environ.get(key) for key in _LANGSMITH_ENV_KEYS}


def _restore_env(snapshot: dict[str, str | None]) -> None:
    for key, value in snapshot.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    obs._configured_state = None


def test_disabled_without_key() -> None:
    saved_env = _snapshot_env()
    saved_conf = obs.observability_conf
    try:
        for key in _LANGSMITH_ENV_KEYS:
            os.environ.pop(key, None)
        os.environ["LANGCHAIN_TRACING"] = "true"
        os.environ["LANGCHAIN_HANDLER"] = "legacy"
        obs.observability_conf = {
            "langsmith": {"enabled": True, "api_key": ""},
        }

        status = obs.configure_langsmith(force=True)

        assert status["enabled"] is False
        assert status["reason"] == "missing_api_key"
        assert os.environ["LANGSMITH_TRACING"] == "false"
        assert "LANGCHAIN_TRACING" not in os.environ
        assert "LANGCHAIN_HANDLER" not in os.environ
    finally:
        obs.observability_conf = saved_conf
        _restore_env(saved_env)


def test_config_key_enables_tracing() -> None:
    saved_env = _snapshot_env()
    saved_conf = obs.observability_conf
    dummy_key = "lsv2_pt_test_only"
    try:
        for key in _LANGSMITH_ENV_KEYS:
            os.environ.pop(key, None)
        obs.observability_conf = {
            "langsmith": {
                "enabled": True,
                "api_key": dummy_key,
                "project": "test-project",
                "environment": "test",
            },
        }

        status = obs.configure_langsmith(force=True)

        assert status["enabled"] is True
        assert status["api_key_source"] == "config"
        assert status["project"] == "test-project"
        assert status["environment"] == "test"
        assert os.environ["LANGSMITH_TRACING"] == "true"
        assert os.environ["LANGSMITH_TRACING_V2"] == "true"
        assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
        assert os.environ["LANGSMITH_PROJECT"] == "test-project"
        assert os.environ["LANGSMITH_API_KEY"] == dummy_key
        assert dummy_key not in str(status)
    finally:
        obs.observability_conf = saved_conf
        _restore_env(saved_env)


def main() -> None:
    tests = [
        test_disabled_without_key,
        test_config_key_enables_tracing,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"\n{len(tests)} 个自检全部通过")


if __name__ == "__main__":
    main()
