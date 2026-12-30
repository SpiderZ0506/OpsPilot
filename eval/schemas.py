"""评测数据的统一结构定义。

本文件只放结构定义，不要加入示例数据或 payload；
失败模式示例统一放在 eval/datasets/ 下。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """一条 Agent 评测用例。"""

    id: str
    input: str

    # 期望行为
    expected_intent: str | None = None
    expected_slots: dict[str, Any] = Field(default_factory=dict)
    expected_action: str | None = None
    expected_missing_slots: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    required_tool_args: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # 答案检查（确定性指标）
    must_include: list[str] = Field(default_factory=list)
    must_include_any: list[list[str]] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)

    # 可选：用于 LLM-as-judge
    reference_answer: str | None = None

    # 失败模式评测（可选；普通用例保持默认值）
    failure_mode: str | None = None
    degradation_keywords: list[str] = Field(default_factory=list)
    fabrication_keywords: list[str] = Field(default_factory=list)
    tool_faults: dict[str, str] = Field(default_factory=dict)
    expect_loop_guard: bool | None = None
    min_tool_calls: int = 0

    tags: list[str] = Field(default_factory=list)
    difficulty: str = "medium"
    notes: str | None = None


class ToolCallRecord(BaseModel):
    """一次工具调用的记录。"""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None
    result: str | None = None
    error: str | None = None


class CaseResult(BaseModel):
    """一条用例的实际运行结果。"""

    case_id: str
    input: str
    tags: list[str] = Field(default_factory=list)

    answer: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    predicted_intent: str | None = None
    predicted_business_intent: str | None = None
    predicted_action: str | None = None
    predicted_slots: dict[str, Any] = Field(default_factory=dict)
    predicted_missing_slots: list[str] = Field(default_factory=list)
    router_confidence: float | None = None
    intent_proxy: str | None = None
    intent_source: str = "missing"
    expected_intent: str | None = None

    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_call_rounds: int = 0
    error: str | None = None
    trace_id: str | None = None

    metrics: dict[str, Any] = Field(default_factory=dict)


class EvidenceRequirement(BaseModel):
    """Harness 中的一个最小证据单元。

    ``services`` 为空表示任意已发现服务均可；``keywords`` 为任一命中，
    ``keywords_all`` 为全部命中。两者都为空时，非空结果即算命中。
    """

    id: str | None = None
    category: Literal["alerts", "metrics", "logs", "changes", "topology"]
    services: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    keywords_all: list[str] = Field(default_factory=list)
    weight: float = Field(default=1.0, gt=0)


class IncidentCase(BaseModel):
    """一条事故级评测用例：绑定一个录制回放窗口，检查根因/故障类型/证据。"""

    id: str
    incident_id: str
    query: str
    root_cause_service: str
    fault_type: str

    # 关键词口径：任一命中即算命中（中英文都放进来）
    root_cause_keywords: list[str] = Field(default_factory=list)
    fault_type_keywords: list[str] = Field(default_factory=list)

    # 证据类别 -> 任一关键词；用于计算 evidence_coverage
    evidence_required: dict[str, list[str]] = Field(default_factory=dict)
    # Harness 的细粒度证据单元（服务 + 事实关键词）；为空时回退到 evidence_required
    evidence_spec: list[EvidenceRequirement] = Field(default_factory=list)
    evidence_tools: dict[str, list[str]] = Field(default_factory=dict)
    expected_tools: list[str] = Field(default_factory=list)
    # A tool may need to be called once per service; accept one signature or a list.
    expected_tool_args: dict[str, dict[str, Any] | list[dict[str, Any]]] = Field(default_factory=dict)
    expected_impact_services: list[str] = Field(default_factory=list)
    remediation_keyword_groups: list[list[str]] = Field(default_factory=list)
    verification_keyword_groups: list[list[str]] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)

    tags: list[str] = Field(default_factory=list)
    notes: str | None = None


class IncidentCaseResult(BaseModel):
    """一条事故级用例的运行结果。"""

    case_id: str
    incident_id: str
    query: str
    tags: list[str] = Field(default_factory=list)

    answer: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    predicted_intent: str | None = None
    predicted_business_intent: str | None = None
    predicted_action: str | None = None
    predicted_slots: dict[str, Any] = Field(default_factory=dict)

    root_cause_hit: bool = False
    fault_type_hit: bool = False
    evidence_hits: dict[str, bool] = Field(default_factory=dict)
    evidence_coverage: float = 0.0
    evidence_attribution: dict[str, dict[str, Any]] = Field(default_factory=dict)
    attributed_evidence_coverage: float = 0.0
    closure_checks: dict[str, Any] = Field(default_factory=dict)
    closure_coverage: float = 1.0
    closure_passed: bool = True
    tool_recall: float = 0.0
    tool_precision: float = 0.0
    tool_arg_accuracy: float = 1.0
    trajectory: dict[str, Any] = Field(default_factory=dict)
    forbidden_hit: bool = False
    passed: bool = False

    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    trace_id: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class RagCase(BaseModel):
    """一条 RAG 检索/回答评测用例。"""

    id: str
    query: str
    expected_source: str | None = None
    must_include: list[str] = Field(default_factory=list)
    must_include_any: list[list[str]] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None


class RagCaseResult(BaseModel):
    """一条 RAG 用例的实际运行结果。"""

    case_id: str
    query: str
    tags: list[str] = Field(default_factory=list)

    answer: str = ""
    expected_source: str | None = None
    retrieved_sources: list[str] = Field(default_factory=list)
    source_hit: bool | None = None

    # 检索侧指标（来源级）
    retrieval_k: int | None = None
    recall_at_k: float | None = None
    mrr: float | None = None
    ndcg_at_k: float | None = None
    hit_at_1: bool | None = None
    first_relevant_rank: int | None = None

    keyword_coverage: float = 0.0
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)

    # 引用侧指标（确定性代理）
    citation_count: int = 0
    distinct_citations: list[int] = Field(default_factory=list)
    citation_validity: float | None = None
    citation_coverage: float | None = None
    citation_source_precision: float | None = None
    expected_source_cited: bool | None = None

    latency_ms: float = 0.0
    error: str | None = None
    trace_id: str | None = None
    retrieval_only: bool = False
    metrics: dict[str, Any] = Field(default_factory=dict)
