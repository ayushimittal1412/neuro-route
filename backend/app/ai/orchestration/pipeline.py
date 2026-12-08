"""
LangGraph workflow definition.
Builds the conditional execution graph and exposes a single `run_inference` entry point.
"""
import uuid
import time
from typing import Optional

from langgraph.graph import StateGraph, END

from app.ai.orchestration.graph_state import GraphState
from app.ai.orchestration.nodes import (
    node_input_validation,
    node_complexity_estimation,
    node_route_generation,
    node_retrieval,
    node_tool_execution,
    node_model_inference,
    node_confidence_evaluation,
    node_verification,
    node_escalation,
    node_final_response,
    node_metrics_logging,
)
from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


def _should_continue_after_validation(state: GraphState) -> str:
    return "complexity_estimation" if state.get("status") != "error" else END


def _should_retrieve(state: GraphState) -> str:
    if state.get("status") == "error":
        return END
    return "retrieval" if state.get("requires_retrieval") else "tool_execution"


def _should_use_tools(state: GraphState) -> str:
    return END if state.get("status") == "error" else "model_inference"


def _after_retrieval(state: GraphState) -> str:
    return "tool_execution" if state.get("requires_tools") else "model_inference"


def _should_verify(state: GraphState) -> str:
    if state.get("status") == "error":
        return "response_assembly"
    return "verification" if state.get("requires_verification") else "confidence_evaluation"


def _after_verification(state: GraphState) -> str:
    return "confidence_evaluation"


def _escalate_or_finish(state: GraphState) -> str:
    if state.get("status") == "error":
        return END

    decision = state.get("confidence_decision", "ACCEPT")
    escalation_count = state.get("escalation_count", 0)
    max_escalations = min(settings.max_escalation_attempts, 2)

    if decision == "ESCALATE" and escalation_count < max_escalations:
        return "escalation"
    return "response_assembly"


def _after_escalation(state: GraphState) -> str:
    """After escalation, re-run inference with the upgraded provider."""
    if (state.get("escalation_count", 0) >= min(settings.max_escalation_attempts, 2)):
        return "response_assembly"
    return "model_inference"


def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    # Add nodes
    graph.add_node("input_validation", node_input_validation)
    graph.add_node("complexity_estimation", node_complexity_estimation)
    graph.add_node("route_generation", node_route_generation)
    graph.add_node("retrieval", node_retrieval)
    graph.add_node("tool_execution", node_tool_execution)
    graph.add_node("model_inference", node_model_inference)
    graph.add_node("verification", node_verification)
    graph.add_node("confidence_evaluation", node_confidence_evaluation)
    graph.add_node("escalation", node_escalation)
    graph.add_node("response_assembly", node_final_response)
    graph.add_node("metrics_logging", node_metrics_logging)

    # Entry point
    graph.set_entry_point("input_validation")

    # Edges
    graph.add_conditional_edges(
        "input_validation",
        _should_continue_after_validation,
        {"complexity_estimation": "complexity_estimation", END: END},
    )
    graph.add_edge("complexity_estimation", "route_generation")
    graph.add_conditional_edges(
        "route_generation",
        _should_retrieve,
        {"retrieval": "retrieval", "tool_execution": "tool_execution"},
    )
    graph.add_conditional_edges(
        "retrieval",
        _after_retrieval,
        {"tool_execution": "tool_execution", "model_inference": "model_inference"},
    )
    # Tool execution is performed once, then the graph proceeds to model inference.
    graph.add_edge("tool_execution", "model_inference")
    graph.add_conditional_edges(
        "model_inference",
        _should_verify,
        {
            "verification": "verification",
            "confidence_evaluation": "confidence_evaluation",
            "response_assembly": "response_assembly",
        },
    )
    graph.add_edge("verification", "confidence_evaluation")
    graph.add_conditional_edges(
        "confidence_evaluation",
        _escalate_or_finish,
        {
            "escalation": "escalation",
            "response_assembly": "response_assembly",
            END: END,
        },
    )
    graph.add_conditional_edges(
        "escalation",
        _after_escalation,
        {"model_inference": "model_inference", "response_assembly": "response_assembly"},
    )
    graph.add_edge("response_assembly", "metrics_logging")
    graph.add_edge("metrics_logging", END)

    return graph


# Compile the graph once at module load
_compiled_graph = None


def get_compiled_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph().compile()
    return _compiled_graph


async def run_inference(
    input_text: str,
    request_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    document_ids: Optional[list[str]] = None,
    max_cost: Optional[float] = None,
    max_tokens: Optional[int] = None,
    force_strategy: Optional[str] = None,
) -> GraphState:
    """
    Main entry point for inference.
    Returns the final GraphState after the full execution graph completes.
    """
    if not request_id:
        request_id = str(uuid.uuid4())

    initial_state: GraphState = {
        "request_id": request_id,
        "input_text": input_text,
        "conversation_id": conversation_id,
        "document_ids": document_ids,
        "max_cost": max_cost,
        "max_tokens": max_tokens,
        "force_strategy": force_strategy,
        "execution_trace": [],
        "escalation_count": 0,
        "escalation_reasons": [],
        "tool_calls": [],
        "retrieved_chunks": [],
        "total_tokens": 0,
        "total_cost": 0.0,
        "start_time_ms": time.monotonic() * 1000,
    }

    graph = get_compiled_graph()
    logger.info("Starting inference", request_id=request_id, length=len(input_text))

    try:
        result = await graph.ainvoke(initial_state)
        logger.info(
            "Inference complete",
            request_id=request_id,
            status=result.get("status"),
            strategy=result.get("strategy"),
            confidence=result.get("confidence_score"),
        )
        return result
    except Exception as e:
        logger.error("Pipeline error", request_id=request_id, error=str(e))
        total_latency = int(time.monotonic() * 1000 - initial_state["start_time_ms"])
        return {
            **initial_state,
            "status": "error",
            "error_message": str(e),
            "final_response": "",
            "total_latency_ms": total_latency,
        }
