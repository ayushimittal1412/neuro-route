"""
LangGraph state definition for the NeuroRoute inference pipeline.
All mutable state flows through this TypedDict across graph nodes.
"""
from typing import Annotated, Optional, Any
from typing_extensions import TypedDict


def merge_execution_trace(left: list[dict], right: list[dict]) -> list[dict]:
    """Merge trace updates without allowing concurrent nodes to overwrite each other."""
    merged = list(left) + list(right)
    for sequence_number, event in enumerate(merged):
        event = dict(event)
        event["sequence_number"] = sequence_number
        merged[sequence_number] = event
    return merged


class GraphState(TypedDict, total=False):
    # Input
    request_id: str
    input_text: str
    conversation_id: Optional[str]
    document_ids: Optional[list[str]]
    max_cost: Optional[float]
    max_tokens: Optional[int]
    force_strategy: Optional[str]

    # Complexity
    complexity: str                         # LOW / MEDIUM / HIGH
    complexity_probabilities: dict[str, float]
    estimated_tokens: int
    requires_retrieval: bool
    requires_tools: bool
    requires_verification: bool
    complexity_reasoning: list[str]
    complexity_model_used: str

    # Routing
    strategy: str
    primary_provider: str
    primary_model: str
    fallback_provider: Optional[str]
    routing_rationale: list[str]
    budget_limited: bool

    # Retrieval
    retrieved_chunks: list[dict]            # [{text, source, score, chunk_index}, ...]
    retrieval_performed: bool

    # Tool execution
    tool_calls: list[dict]                  # [{tool_name, input, output, success, duration_ms}, ...]
    tools_performed: bool

    # Model inference
    model_response: str
    model_provider_used: str
    model_name_used: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    inference_latency_ms: int
    cost_estimated: float
    cost_is_estimate: bool

    # Confidence
    confidence_score: Optional[float]
    confidence_signals: dict[str, float]
    confidence_decision: str               # ACCEPT / ESCALATE

    # Verification
    verification_response: Optional[str]
    verification_agreement: Optional[float]
    verification_performed: bool

    # Escalation
    escalation_count: int
    escalation_reasons: list[str]
    escalation_failed: bool

    # Final output
    final_response: str
    status: str                            # success / error / uncertain

    # Execution trace (list of node records appended by each node)
    execution_trace: Annotated[list[dict], merge_execution_trace]

    # Budget tracking
    total_latency_ms: int
    total_cost: float
    start_time_ms: float

    # Error
    error_message: Optional[str]
    error_node: Optional[str]
