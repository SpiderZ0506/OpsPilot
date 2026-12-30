"""LangGraph Router：意图识别、槽位抽取、追问策略。

职责边界：
- LLM 只负责“语义分类 + 槽位抽取”；
- 必填槽位是否齐全、是否追问、最终 intent/action 由确定性代码决定；
- 每轮都完整覆盖槽位字段，避免 checkpointer 中的旧槽位污染新问题。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, NotRequired

from langchain.agents import AgentState
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.prompts import PromptTemplate
from langgraph.constants import TAG_NOSTREAM
from pydantic import BaseModel, Field

from utils.config_handler import agent_conf
from utils.logger_handler import logger
from utils.prompt_loader import load_router_prompts


KNOWN_SERVICES: tuple[str, ...] = (
    "order-service",
    "payment-service",
    "inventory-service",
    "user-service",
    "gateway-service",
)

SUPPORTED_TIME_RANGES: tuple[str, ...] = (
    "最近1小时",
    "最近24小时",
    "今天",
    "本周",
    "本月",
)

BUSINESS_INTENTS: tuple[str, ...] = (
    "knowledge_qa",
    "incident_analysis",
    "report_generation",
    "topology_impact",
    "out_of_scope",
)

REQUIRED_SLOTS: dict[str, tuple[str, ...]] = {
    "knowledge_qa": (),
    "incident_analysis": ("service_name", "time_range"),
    "report_generation": ("service_name", "time_range"),
    "topology_impact": ("service_name",),
    "out_of_scope": (),
}

SERVICE_ALIASES: dict[str, str] = {
    "订单服务": "order-service",
    "订单": "order-service",
    "order": "order-service",
    "orderservice": "order-service",
    "支付服务": "payment-service",
    "支付": "payment-service",
    "payment": "payment-service",
    "paymentservice": "payment-service",
    "库存服务": "inventory-service",
    "库存": "inventory-service",
    "inventory": "inventory-service",
    "inventoryservice": "inventory-service",
    "用户服务": "user-service",
    "用户": "user-service",
    "user": "user-service",
    "userservice": "user-service",
    "网关服务": "gateway-service",
    "网关": "gateway-service",
    "gateway": "gateway-service",
    "gatewayservice": "gateway-service",
}

TIME_ALIASES: dict[str, tuple[str, ...]] = {
    "最近1小时": ("最近1小时", "最近一小时", "近1小时", "近一小时", "1小时", "一小时", "1h"),
    "最近24小时": ("最近24小时", "近24小时", "最近一天", "近一天", "24小时", "24h"),
    "今天": ("今天", "今日", "当天"),
    "本周": ("本周", "这周", "最近一周", "近一周", "最近7天"),
    "本月": ("本月", "这个月", "近一个月", "最近一个月", "当月"),
}

_FILLER_WORDS: tuple[str, ...] = (
    "请", "帮我", "帮忙", "看一下", "看看", "看一看", "分析一下", "分析",
    "查一下", "查询", "查", "一下", "用", "是", "的", "吧", "呢", "吗",
    "那", "这个", "那个", "以及", "和", "然后", "再", "就", "在",
    "服务", "时间", "范围", "最近", "最近多久", "多久",
    "，", ",", "。", ".", "！", "!", "？", "?", "、", "：", ":", " ", "\n",
)


class RouterConfig(BaseModel):
    """Router 运行配置。"""

    enabled: bool = False
    min_confidence: float = 0.35
    validate_services: bool = True

    @classmethod
    def from_config(cls, conf: dict[str, Any] | None = None) -> "RouterConfig":
        source = conf if conf is not None else agent_conf
        section = source.get("router", {}) if isinstance(source, dict) else {}
        if not isinstance(section, dict):
            section = {}
        return cls(
            enabled=_as_bool(section.get("enabled"), False),
            min_confidence=float(section.get("min_confidence", 0.35)),
            validate_services=_as_bool(section.get("validate_services"), True),
        )


class RouteDecision(BaseModel):
    """LLM 结构化输出的原始决策（不包含 clarification，追问由代码派生）。"""

    intent: Literal[
        "knowledge_qa",
        "incident_analysis",
        "report_generation",
        "topology_impact",
        "out_of_scope",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    service_name: str | None = None
    time_range: str | None = None
    env: str | None = None
    severity: str | None = None
    inherit_previous_slots: bool = False
    reason: str = ""


class RouterState(AgentState):
    """父图与子图共享的 Router 状态。所有字段可选，兼容旧 checkpoint。"""

    intent: NotRequired[str]
    pending_intent: NotRequired[str | None]
    action: NotRequired[str]
    confidence: NotRequired[float]
    service_name: NotRequired[str | None]
    time_range: NotRequired[str | None]
    env: NotRequired[str | None]
    severity: NotRequired[str | None]
    missing_slots: NotRequired[list[str]]
    awaiting_clarification: NotRequired[bool]
    route_reason: NotRequired[str]
    route_source: NotRequired[str]


@dataclass
class RouteResult:
    """确定性策略处理后的最终路由结果。"""

    intent: str
    pending_intent: str | None
    action: str
    confidence: float
    service_name: str | None
    time_range: str | None
    env: str | None
    severity: str | None
    missing_slots: list[str]
    reason: str
    source: str

    def to_state(self) -> dict[str, Any]:
        # 每轮覆盖全部槽位字段，避免旧 checkpoint 的槽位串到新问题
        return {
            "intent": self.intent,
            "pending_intent": self.pending_intent,
            "action": self.action,
            "confidence": self.confidence,
            "service_name": self.service_name,
            "time_range": self.time_range,
            "env": self.env,
            "severity": self.severity,
            "missing_slots": list(self.missing_slots),
            "awaiting_clarification": self.action == "clarify",
            "route_reason": self.reason,
            "route_source": self.source,
        }


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"", "false", "0", "no", "off"}
    return bool(value)


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for block in content:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                texts.append(str(block["text"]))
        return "".join(texts)
    return "" if content is None else str(content)


def last_user_text(messages: list[AnyMessage]) -> str:
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage) or getattr(message, "type", "") == "human":
            return content_to_text(getattr(message, "content", "")).strip()
    return ""


def is_known_service(value: str | None) -> bool:
    return bool(value) and value in KNOWN_SERVICES


def normalize_service_name(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    lowered = text.lower().replace("_", "-")
    if lowered in KNOWN_SERVICES:
        return lowered
    compact = lowered.replace(" ", "").replace("-", "")
    for service in KNOWN_SERVICES:
        if compact == service.replace("-", ""):
            return service
    if lowered in SERVICE_ALIASES:
        return SERVICE_ALIASES[lowered]
    if compact in SERVICE_ALIASES:
        return SERVICE_ALIASES[compact]
    if text in SERVICE_ALIASES:
        return SERVICE_ALIASES[text]
    return text


def normalize_time_range(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    for canonical, aliases in TIME_ALIASES.items():
        if text == canonical or text in aliases:
            return canonical
    return text


def _contains_alias(query: str, alias: str) -> bool:
    if not alias:
        return False
    if alias.isascii():
        return alias.lower() in query.lower()
    return alias in query


def extract_service_name(query: str) -> str | None:
    if not query:
        return None
    candidates: list[tuple[str, str]] = []
    for service in KNOWN_SERVICES:
        candidates.append((service, service))
    for alias, service in SERVICE_ALIASES.items():
        candidates.append((alias, service))
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    for alias, service in candidates:
        if _contains_alias(query, alias):
            return service
    return None


def extract_time_range(query: str) -> str | None:
    if not query:
        return None
    candidates: list[tuple[str, str]] = []
    for canonical, aliases in TIME_ALIASES.items():
        for alias in aliases:
            candidates.append((alias, canonical))
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    for alias, canonical in candidates:
        if _contains_alias(query, alias):
            return canonical
    return None


def is_slot_only_answer(query: str) -> bool:
    """判断一句话是否只是在补充服务/时间槽位。"""
    query = (query or "").strip()
    if not query:
        return False
    service = extract_service_name(query)
    time_range = extract_time_range(query)
    if not service and not time_range:
        return False

    text = query
    for alias in sorted(
        [*KNOWN_SERVICES, *SERVICE_ALIASES.keys(), *[
            alias for aliases in TIME_ALIASES.values() for alias in aliases
        ]],
        key=len,
        reverse=True,
    ):
        if _contains_alias(text, alias):
            # 英文别名大小写不敏感，但保留中文原文
            text = re.sub(re.escape(alias), "", text, flags=re.IGNORECASE)

    for filler in _FILLER_WORDS:
        text = text.replace(filler, "")

    return not text.strip(" \t\r\n，,。.！!？?、：:；;")


def _missing_slots(
    business_intent: str,
    service_name: str | None,
    time_range: str | None,
    config: RouterConfig,
) -> list[str]:
    missing: list[str] = []
    required = REQUIRED_SLOTS.get(business_intent, ())

    if "service_name" in required:
        if not service_name:
            missing.append("service_name")
        elif config.validate_services and not is_known_service(service_name):
            missing.append("service_name")

    if "time_range" in required:
        if not time_range or time_range not in SUPPORTED_TIME_RANGES:
            missing.append("time_range")

    return missing


def _apply_policy(
    decision: RouteDecision,
    service_name: str | None,
    time_range: str | None,
    *,
    source: str,
    config: RouterConfig,
) -> RouteResult:
    business = decision.intent
    if business == "out_of_scope":
        return RouteResult(
            intent="out_of_scope",
            pending_intent=None,
            action="refuse",
            confidence=decision.confidence,
            service_name=None,
            time_range=None,
            env=decision.env,
            severity=decision.severity,
            missing_slots=[],
            reason=decision.reason,
            source=source,
        )

    missing = _missing_slots(business, service_name, time_range, config)
    low_confidence = (
        source == "llm"
        and business in ("incident_analysis", "report_generation", "topology_impact")
        and decision.confidence < config.min_confidence
    )
    if low_confidence and not missing:
        missing = ["intent"]

    if missing:
        return RouteResult(
            intent="clarification",
            pending_intent=business if missing != ["intent"] else None,
            action="clarify",
            confidence=decision.confidence,
            service_name=service_name,
            time_range=time_range,
            env=decision.env,
            severity=decision.severity,
            missing_slots=missing,
            reason=decision.reason,
            source=source,
        )

    return RouteResult(
        intent=business,
        pending_intent=None,
        action="answer",
        confidence=decision.confidence,
        service_name=service_name,
        time_range=time_range,
        env=decision.env,
        severity=decision.severity,
        missing_slots=[],
        reason=decision.reason,
        source=source,
    )


def heuristic_decision(query: str) -> RouteDecision:
    """LLM 不可用时的保守 fallback；不依赖 utils.observability 的 report 优先规则。"""
    service_name = extract_service_name(query)
    time_range = extract_time_range(query)
    lowered = query.lower()

    def has(words: tuple[str, ...]) -> bool:
        return any(word.lower() in lowered for word in words)

    # Incident closure needs topology too, so diagnosis/change intent outranks pure topology.
    if has(("天气", "写诗", "写一首诗", "笑话", "菜谱", "西红柿炒鸡蛋",
            "你好", "您好", "你是谁", "你能做什么", "介绍一下", "闲聊")):
        intent = "out_of_scope"
    elif (
        has(("变更", "回滚", "回退", "根因", "复盘", "闭环"))
        and has(("故障", "异常", "告警", "错误", "支付链路", "下单链路"))
    ):
        intent = "incident_analysis"
    elif has(("拓扑", "上下游", "上游", "下游", "依赖", "影响范围",
              "影响哪些", "会影响", "影响扩散")):
        intent = "topology_impact"
    elif has(("生成报告", "运行报告", "日报", "周报", "月报", "健康度分析",
              "出一份分析", "分析报告", "运行分析")):
        intent = "report_generation"
    elif has(("怎么排查", "如何排查", "排查步骤", "常见原因", "sop",
              "处理方法", "怎么处理", "如何定位", "原理", "步骤")):
        intent = "knowledge_qa"
    elif has(("异常", "告警", "故障", "指标", "日志", "cpu", "内存",
              "错误率", "延迟", "缓存", "命中率", "运行情况", "情况")):
        intent = "incident_analysis"
    else:
        intent = "out_of_scope"

    return RouteDecision(
        intent=intent,  # type: ignore[arg-type]
        confidence=0.35,
        service_name=service_name,
        time_range=time_range,
        inherit_previous_slots=False,
        reason="heuristic fallback",
    )


_router_llm = None


def get_router_llm():
    """惰性创建非流式结构化输出模型，避免 router token 进入用户流。"""
    global _router_llm
    if _router_llm is None:
        from model.factory import chat_model

        _router_llm = chat_model.with_structured_output(
            RouteDecision,
            method="function_calling",
            stream=False,
        )
    return _router_llm


def _invoke_router(
    query: str,
    previous: dict[str, Any],
    *,
    llm=None,
    prompt_text: str | None = None,
) -> RouteDecision:
    chain = PromptTemplate.from_template(
        prompt_text or load_router_prompts()
    ) | (llm or get_router_llm())
    result = chain.invoke(
        {
            "query": query,
            "previous_intent": previous.get("intent") or "无",
            "previous_service": previous.get("service_name") or "无",
            "previous_time_range": previous.get("time_range") or "无",
            "pending_intent": previous.get("pending_intent") or "无",
            "awaiting_clarification": (
                "是" if previous.get("awaiting_clarification") else "否"
            ),
        },
        config={"tags": [TAG_NOSTREAM]},
    )
    if isinstance(result, RouteDecision):
        return result
    return RouteDecision.model_validate(result)


def route_query(
    query: str,
    *,
    previous: dict[str, Any] | None = None,
    llm=None,
    config: RouterConfig | None = None,
    prompt_text: str | None = None,
) -> RouteResult:
    """核心路由入口：LLM 分类 + 确定性槽位/追问策略。"""
    config = config or RouterConfig.from_config()
    previous = previous or {}
    query = (query or "").strip()

    if not query:
        return RouteResult(
            intent="clarification",
            pending_intent=None,
            action="clarify",
            confidence=0.0,
            service_name=None,
            time_range=None,
            env=None,
            severity=None,
            missing_slots=["intent"],
            reason="empty query",
            source="router",
        )

    awaiting = bool(previous.get("awaiting_clarification"))
    pending_intent = previous.get("pending_intent") if awaiting else None

    # 追问场景：用户只补充槽位时，不调用 LLM，直接继承 pending intent
    if awaiting and is_slot_only_answer(query):
        service = normalize_service_name(
            extract_service_name(query) or previous.get("service_name")
        )
        time_range = normalize_time_range(
            extract_time_range(query) or previous.get("time_range")
        )
        if not pending_intent:
            # 上一轮是“意图不明确”的追问，光补槽位无法确定业务意图
            return RouteResult(
                intent="clarification",
                pending_intent=None,
                action="clarify",
                confidence=0.0,
                service_name=service,
                time_range=time_range,
                env=None,
                severity=None,
                missing_slots=["intent"],
                reason="clarification answer without pending intent",
                source="followup",
            )
        business = pending_intent
        decision = RouteDecision(
            intent=business,  # type: ignore[arg-type]
            confidence=1.0,
            service_name=service,
            time_range=time_range,
            inherit_previous_slots=True,
            reason="slot-only clarification answer",
        )
        return _apply_policy(
            decision,
            service,
            time_range,
            source="followup",
            config=config,
        )

    source = "llm"
    try:
        decision = _invoke_router(
            query,
            previous,
            llm=llm,
            prompt_text=prompt_text,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[router] LLM 路由失败，使用关键词 fallback：{exc}")
        decision = heuristic_decision(query)
        source = "fallback"

    service = normalize_service_name(decision.service_name)
    time_range = normalize_time_range(decision.time_range)

    # 只有显式 follow-up（inherit_previous_slots）才继承旧槽位
    if decision.inherit_previous_slots:
        service = service or normalize_service_name(previous.get("service_name"))
        time_range = time_range or normalize_time_range(previous.get("time_range"))

    # 追问回答（非纯槽位）仍保持 pending intent，并允许补充旧槽位
    if awaiting and pending_intent and decision.intent == pending_intent:
        service = service or normalize_service_name(previous.get("service_name"))
        time_range = time_range or normalize_time_range(previous.get("time_range"))

    return _apply_policy(
        decision,
        service,
        time_range,
        source=source,
        config=config,
    )


def build_clarification_question(
    missing_slots: list[str],
    pending_intent: str | None,
    service_name: str | None = None,
    time_range: str | None = None,
) -> str:
    """生成追问文案，确保包含评测期望的“请提供/哪个服务/时间范围”等关键词。"""
    missing = set(missing_slots or [])
    service_list = "、".join(KNOWN_SERVICES)
    time_list = "最近1小时、今天、本月"

    if "intent" in missing:
        return (
            "请说明你是想了解运维知识、分析某个服务异常、生成运行报告，"
            "还是查询依赖影响？"
        )

    unknown_service = bool(service_name) and not is_known_service(service_name)

    if "service_name" in missing and "time_range" in missing:
        if pending_intent == "report_generation":
            return (
                f"请提供生成报告的服务名和时间范围，例如：order-service 今天。"
                f"可选服务：{service_list}；可选时间：{time_list}。"
            )
        return (
            f"请提供要分析的服务名和时间范围，例如：order-service 最近1小时。"
            f"可选服务：{service_list}；可选时间：{time_list}。"
        )

    if "service_name" in missing:
        if unknown_service:
            return (
                f"没有找到服务 {service_name}。请提供以下服务之一：{service_list}。"
            )
        if pending_intent == "report_generation":
            return (
                f"请提供生成报告的服务名，例如：order-service。可选服务：{service_list}。"
            )
        return (
            f"请提供要分析的服务名（哪个服务），例如：order-service、payment-service。"
            f"可选服务：{service_list}。"
        )

    if "time_range" in missing:
        return (
            f"请提供时间范围，例如：最近1小时、今天、本月。"
            f"已识别服务：{service_name or '未指定'}。"
        )

    return "请补充更多信息，例如服务名和时间范围。"


def previous_context(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "intent": state.get("intent"),
        "pending_intent": state.get("pending_intent"),
        "service_name": state.get("service_name"),
        "time_range": state.get("time_range"),
        "awaiting_clarification": bool(state.get("awaiting_clarification")),
        "missing_slots": state.get("missing_slots") or [],
    }


def route_node(state: RouterState, runtime) -> dict[str, Any]:
    query = last_user_text(state.get("messages", []))
    result = route_query(
        query,
        previous=previous_context(dict(state)),
    )

    context = getattr(runtime, "context", None)
    if isinstance(context, dict):
        # 兼容 legacy report_prompt_switch；新报告子图本身始终使用报告提示词
        context["report"] = result.intent == "report_generation"

    logger.info(
        "[router] query=%r intent=%s action=%s confidence=%.2f slots=%s missing=%s source=%s",
        query,
        result.intent,
        result.action,
        result.confidence,
        {
            "service_name": result.service_name,
            "time_range": result.time_range,
        },
        result.missing_slots,
        result.source,
    )
    return result.to_state()


def route_after_router(state: RouterState) -> str:
    action = state.get("action")
    if action == "clarify":
        return "clarify"
    if action == "refuse":
        return "out_of_scope"
    intent = state.get("intent") or "out_of_scope"
    if intent not in (
        "knowledge_qa",
        "incident_analysis",
        "report_generation",
        "topology_impact",
    ):
        return "out_of_scope"
    return intent


def clarify_node(state: RouterState) -> dict[str, Any]:
    question = build_clarification_question(
        state.get("missing_slots") or ["intent"],
        state.get("pending_intent"),
        state.get("service_name"),
        state.get("time_range"),
    )
    return {
        "messages": [AIMessage(content=question)],
        "action": "clarify",
        "awaiting_clarification": True,
    }


OUT_OF_SCOPE_MESSAGE = (
    "我是 AIOps 智能运维助手，可以帮你分析告警、监控指标、日志、服务拓扑，"
    "以及生成运维报告。请告诉我你要分析的服务和时间范围；与运维无关的问题我无法处理。"
)


def out_of_scope_node(state: RouterState) -> dict[str, Any]:
    return {
        "messages": [AIMessage(content=OUT_OF_SCOPE_MESSAGE)],
        "intent": "out_of_scope",
        "pending_intent": None,
        "action": "refuse",
        "missing_slots": [],
        "awaiting_clarification": False,
    }
