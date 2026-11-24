"""LangSmith 可观测性配置与 trace 辅助。

本模块只依赖 config_handler / logger_handler 和标准库，不导入
model.factory 或 agent.*，避免和模型初始化形成循环依赖。
"""

from __future__ import annotations

import os
import uuid
from typing import Any

from utils.config_handler import observability_conf
from utils.logger_handler import logger

_configured_state: dict[str, Any] | None = None

_KNOWN_SERVICES = (
    "order-service",
    "payment-service",
    "inventory-service",
    "user-service",
    "gateway-service",
)

# 顺序即优先级：命中的类别越靠前，越先返回。
_INTENT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("report_generation", ("报告", "日报", "周报", "月报", "运行情况", "健康度")),
    ("out_of_scope", ("天气", "写诗", "写一首诗", "笑话", "菜谱", "西红柿炒鸡蛋")),
    ("topology_impact", ("拓扑", "上下游", "上游", "下游", "依赖", "影响扩散", "影响范围")),
    ("clarification", ("哪个服务", "什么时间", "哪台机器", "哪一个")),
    ("knowledge_qa", ("怎么排查", "如何排查", "排查步骤", "步骤", "处理方法", "SOP", "常见原因")),
    ("incident_analysis", ("异常", "告警", "故障", "根因", "指标", "CPU", "内存", "错误率", "延迟")),
)


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"", "false", "0", "no", "off"}
    return bool(value)


def _first_non_empty(*values: Any) -> str | None:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _langsmith_section() -> dict[str, Any]:
    if not isinstance(observability_conf, dict):
        return {}
    section = observability_conf.get("langsmith", {})
    return section if isinstance(section, dict) else {}


def _parse_sampling_rate(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        rate = float(value)
    except (TypeError, ValueError):
        logger.warning("LangSmith sampling_rate 不是合法数字，已忽略")
        return None
    if not 0.0 <= rate <= 1.0:
        logger.warning("LangSmith sampling_rate 必须在 0~1 之间，已忽略")
        return None
    return rate


def configure_langsmith(force: bool = False) -> dict[str, Any]:
    """读取配置并设置 LangSmith 环境变量。

    返回的状态只包含安全信息，不包含 API Key 原文。
    """
    global _configured_state

    if _configured_state is not None and not force:
        return dict(_configured_state)

    conf = _langsmith_section()

    config_api_key = _first_non_empty(conf.get("api_key"))
    if config_api_key:
        api_key = config_api_key
        api_key_source = "config"
    else:
        api_key = _first_non_empty(
            os.getenv("LANGSMITH_API_KEY"),
            os.getenv("LANGCHAIN_API_KEY"),
        )
        api_key_source = "env" if api_key else None

    explicit_enabled = conf.get("enabled") if "enabled" in conf else None
    if explicit_enabled is not None:
        enabled = _as_bool(explicit_enabled, True)
    else:
        env_tracing = _first_non_empty(
            os.getenv("LANGSMITH_TRACING"),
            os.getenv("LANGCHAIN_TRACING_V2"),
        )
        enabled = _as_bool(env_tracing, True) if env_tracing is not None else True

    project = _first_non_empty(
        conf.get("project"),
        os.getenv("LANGSMITH_PROJECT"),
        os.getenv("LANGCHAIN_PROJECT"),
        "aiops-agent",
    )
    endpoint = _first_non_empty(
        conf.get("endpoint"),
        os.getenv("LANGSMITH_ENDPOINT"),
        os.getenv("LANGCHAIN_ENDPOINT"),
    )
    workspace_id = _first_non_empty(
        conf.get("workspace_id"),
        os.getenv("LANGSMITH_WORKSPACE_ID"),
    )
    environment = _first_non_empty(
        conf.get("environment"),
        os.getenv("AIOPS_ENV"),
        "local",
    )
    sampling_rate = _parse_sampling_rate(conf.get("sampling_rate"))

    should_enable = bool(enabled and api_key)
    reason = "ok"
    if not enabled:
        reason = "disabled_by_config"
    elif not api_key:
        reason = "missing_api_key"

    if should_enable:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGCHAIN_API_KEY"] = api_key
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ["LANGCHAIN_PROJECT"] = project
        if endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = endpoint
            os.environ["LANGCHAIN_ENDPOINT"] = endpoint
        if workspace_id:
            os.environ["LANGSMITH_WORKSPACE_ID"] = workspace_id
        if sampling_rate is not None and sampling_rate < 1.0:
            os.environ["LANGSMITH_TRACING_SAMPLING_RATE"] = str(sampling_rate)
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGSMITH_TRACING_V2"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        # 旧版 v1 变量如果残留且 v2 被关闭，callback manager 会抛 RuntimeError。
        os.environ.pop("LANGCHAIN_TRACING", None)
        os.environ.pop("LANGCHAIN_HANDLER", None)

    # LangSmith 的 env 读取有 lru_cache，配置后需要清理。
    try:
        from langsmith.utils import get_env_var, get_tracer_project

        get_env_var.cache_clear()
        get_tracer_project.cache_clear()
    except Exception:  # noqa: BLE001 - 不同版本 API 可能变化
        pass

    if should_enable:
        logger.info(
            "LangSmith tracing enabled: project=%s endpoint=%s environment=%s",
            project,
            endpoint or "default",
            environment,
        )
    else:
        logger.warning(
            "LangSmith tracing disabled: reason=%s（请在 config/observability.yml "
            "的 langsmith.api_key 填写，或设置 LANGSMITH_API_KEY）",
            reason,
        )

    _configured_state = {
        "enabled": should_enable,
        "api_key_configured": bool(api_key),
        "api_key_source": api_key_source,
        "project": project,
        "endpoint": endpoint,
        "environment": environment,
        "reason": reason,
    }
    return dict(_configured_state)


def new_trace_id() -> str:
    """生成 trace id；同时作为 LangSmith root run id。"""
    return str(uuid.uuid4())


def build_trace_config(
    *,
    trace_id: str,
    run_name: str,
    entrypoint: str,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    conversation_id: str | None = None,
    user_id: str = "local",
    memory_enabled: bool = False,
    environment: str | None = None,
) -> dict[str, Any]:
    """构造 RunnableConfig，供 agent.stream / invoke 使用。"""
    trace_metadata: dict[str, Any] = {
        "trace_id": trace_id,
        "entrypoint": entrypoint,
        "user_id": user_id,
    }
    if conversation_id:
        trace_metadata["conversation_id"] = str(conversation_id)
        # LangSmith Threads 用 metadata.thread_id 归组。
        trace_metadata["thread_id"] = str(conversation_id)
    if environment:
        trace_metadata["environment"] = environment
    if metadata:
        trace_metadata.update(metadata)

    tag_list: list[str] = []
    for tag in ["aiops", f"entrypoint:{entrypoint}", *(tags or [])]:
        if tag and tag not in tag_list:
            tag_list.append(tag)

    config: dict[str, Any] = {
        "run_id": trace_id,
        "run_name": run_name,
        "tags": tag_list,
        "metadata": trace_metadata,
    }
    if memory_enabled and conversation_id:
        config["configurable"] = {"thread_id": str(conversation_id)}
    return config


def infer_service_hint(query: str) -> str:
    """从用户问题中匹配已知 mock 服务名，仅用于 trace 筛选。"""
    matched = [service for service in _KNOWN_SERVICES if service in query]
    return ",".join(matched) if matched else "unknown"


def infer_intent_hint(query: str) -> str:
    """用关键词粗略推断意图，仅用于 trace 筛选，不代表 Router 输出。"""
    rules = dict(_INTENT_RULES)

    for intent in (
        "report_generation",
        "out_of_scope",
        "topology_impact",
        "clarification",
    ):
        if any(keyword in query for keyword in rules[intent]):
            return intent

    # 没有服务名、但要求分析异常/告警，大概率是缺槽位需要追问。
    if (
        not any(service in query for service in _KNOWN_SERVICES)
        and any(word in query for word in ("分析", "看看", "查一下"))
        and any(word in query for word in ("异常", "告警", "故障", "情况"))
    ):
        return "clarification"

    for intent in ("knowledge_qa", "incident_analysis"):
        if any(keyword in query for keyword in rules[intent]):
            return intent

    return "unknown"


def flush_traces(timeout: float = 5.0) -> None:
    """短生命周期进程（CLI / 评测）退出前等待 LangSmith 后台发送完成。"""
    state = _configured_state
    if not state or not state.get("enabled"):
        return
    try:
        from langsmith.run_trees import get_cached_client

        get_cached_client().flush(timeout=timeout)
    except Exception:  # noqa: BLE001 - 网络/版本问题不应影响主流程
        logger.debug("LangSmith flush 失败", exc_info=True)
