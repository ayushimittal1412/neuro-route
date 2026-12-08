"""
LangGraph node implementations for the NeuroRoute inference pipeline.
Each node is a pure async function: (GraphState) -> partial GraphState update.
Nodes append to execution_trace so the frontend can visualize the actual path taken.
"""
import time
import asyncio
from typing import Optional

from app.ai.orchestration.graph_state import GraphState
from app.ai.complexity.estimator import get_estimator
from app.ai.routing.router import get_router
from app.ai.providers.registry import get_provider_registry, select_provider_with_fallback
from app.ai.confidence.scorer import calculate_confidence
from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


def _trace(state: GraphState, node_name: str, status: str, duration_ms: int,
           input_meta: Optional[dict] = None, output_meta: Optional[dict] = None,
           error: Optional[str] = None) -> list[dict]:
    """Create one trace entry for the reducer to append."""
    return [{
        "node_name": node_name,
        "node_status": status,
        "duration_ms": duration_ms,
        "input_metadata": input_meta or {},
        "output_metadata": output_meta or {},
        "error_message": error,
        "sequence_number": len(state.get("execution_trace", [])),
    }]


# ---------------------------------------------------------------------------
# NODE 1: Input Validation
# ---------------------------------------------------------------------------
async def node_input_validation(state: GraphState) -> dict:
    start = time.monotonic()
    text = state.get("input_text", "").strip()

    if not text:
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(state, "input_validation", "error", duration_ms,
                        error="Empty input")
        return {
            "status": "error",
            "error_message": "Input text is empty.",
            "error_node": "input_validation",
            "execution_trace": traces,
        }

    if len(text) > 50000:
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(state, "input_validation", "error", duration_ms,
                        error="Input exceeds 50,000 characters")
        return {
            "status": "error",
            "error_message": "Input exceeds maximum length (50,000 characters).",
            "error_node": "input_validation",
            "execution_trace": traces,
        }

    duration_ms = int((time.monotonic() - start) * 1000)
    traces = _trace(state, "input_validation", "success", duration_ms,
                    output_meta={"length": len(text), "word_count": len(text.split())})
    return {
        "status": "running",
        "input_text": text,
        "escalation_count": state.get("escalation_count", 0),
        "execution_trace": traces,
    }


# ---------------------------------------------------------------------------
# NODE 2: Complexity Estimation
# ---------------------------------------------------------------------------
async def node_complexity_estimation(state: GraphState) -> dict:
    start = time.monotonic()
    text = state.get("input_text", "")

    try:
        estimator = get_estimator()
        estimate = estimator.estimate(text)
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(
            state, "complexity_estimation", "success", duration_ms,
            input_meta={"query_length": len(text)},
            output_meta={
                "complexity": estimate.complexity,
                "probabilities": estimate.probabilities,
                "estimated_tokens": estimate.estimated_tokens,
                "model_used": estimate.model_used,
            },
        )
        return {
            "complexity": estimate.complexity,
            "complexity_probabilities": estimate.probabilities,
            "estimated_tokens": estimate.estimated_tokens,
            "requires_retrieval": estimate.requires_retrieval,
            "requires_tools": estimate.requires_tools,
            "requires_verification": estimate.requires_verification,
            "complexity_reasoning": estimate.reasoning,
            "complexity_model_used": estimate.model_used,
            "execution_trace": traces,
        }
    except Exception as e:
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(state, "complexity_estimation", "error", duration_ms, error=str(e))
        logger.error("Complexity estimation failed", error=str(e))
        # Fallback: treat as MEDIUM so we don't block execution
        return {
            "complexity": "MEDIUM",
            "complexity_probabilities": {"LOW": 0.2, "MEDIUM": 0.6, "HIGH": 0.2},
            "estimated_tokens": 500,
            "requires_retrieval": False,
            "requires_tools": False,
            "requires_verification": False,
            "complexity_reasoning": ["Estimation failed — defaulting to MEDIUM"],
            "complexity_model_used": "fallback",
            "execution_trace": traces,
        }


# ---------------------------------------------------------------------------
# NODE 3: Route Generation
# ---------------------------------------------------------------------------
async def node_route_generation(state: GraphState) -> dict:
    start = time.monotonic()
    from app.ai.complexity.estimator import ComplexityEstimate

    # Respect force_strategy if set (for testing/benchmarking)
    if state.get("force_strategy"):
        strategy = state["force_strategy"]
        # Map forced strategy to a provider
        provider_map = {
            "DIRECT_LOCAL": ("ollama", settings.ollama_model),
            "MEDIUM_DIRECT": ("gemini", settings.gemini_model),
            "ADVANCED_DIRECT": ("gemini", settings.gemini_model),
        }
        provider, model = provider_map.get(strategy, ("gemini", settings.gemini_model))
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(state, "route_generation", "success", duration_ms,
                        output_meta={"strategy": strategy, "forced": True})
        return {
            "strategy": strategy,
            "primary_provider": provider,
            "primary_model": model,
            "fallback_provider": None,
            "routing_rationale": [f"Strategy forced to {strategy}"],
            "budget_limited": False,
            "execution_trace": traces,
        }

    estimate = ComplexityEstimate(
        complexity=state.get("complexity", "MEDIUM"),
        probabilities=state.get("complexity_probabilities", {}),
        estimated_tokens=state.get("estimated_tokens", 500),
        requires_retrieval=state.get("requires_retrieval", False),
        requires_tools=state.get("requires_tools", False),
        requires_verification=state.get("requires_verification", False),
        reasoning=state.get("complexity_reasoning", []),
    )

    router = get_router()
    decision = router.route(estimate, max_cost=state.get("max_cost"))

    duration_ms = int((time.monotonic() - start) * 1000)
    traces = _trace(
        state, "route_generation", "success", duration_ms,
        output_meta={
            "strategy": decision.strategy,
            "provider": decision.primary_provider,
            "model": decision.primary_model,
            "rationale": decision.rationale,
        },
    )
    return {
        "strategy": decision.strategy,
        "primary_provider": decision.primary_provider,
        "primary_model": decision.primary_model,
        "fallback_provider": decision.fallback_provider,
        "routing_rationale": decision.rationale,
        "budget_limited": decision.budget_limited,
        "requires_retrieval": decision.use_retrieval,
        "requires_tools": decision.use_tools,
        "requires_verification": decision.use_verification,
        "execution_trace": traces,
    }


# ---------------------------------------------------------------------------
# NODE 4: Document Retrieval (RAG)
# ---------------------------------------------------------------------------
async def node_retrieval(state: GraphState) -> dict:
    if not state.get("requires_retrieval"):
        traces = _trace(state, "retrieval", "skipped", 0,
                        output_meta={"reason": "retrieval not required"})
        return {"retrieval_performed": False, "retrieved_chunks": [], "execution_trace": traces}

    start = time.monotonic()
    try:
        from app.ai.rag.retrieval import get_retrieval_service
        retrieval = get_retrieval_service()
        query = state.get("input_text", "")
        doc_ids = state.get("document_ids")
        chunks = await retrieval.search(query, document_ids=doc_ids, top_k=5)
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(
            state, "retrieval", "success", duration_ms,
            output_meta={"chunks_retrieved": len(chunks)},
        )
        return {
            "retrieved_chunks": chunks,
            "retrieval_performed": True,
            "execution_trace": traces,
        }
    except Exception as e:
        duration_ms = int((time.monotonic() - start) * 1000)
        logger.warning("Retrieval failed", error=str(e))
        traces = _trace(state, "retrieval", "error", duration_ms, error=str(e))
        return {"retrieval_performed": False, "retrieved_chunks": [], "execution_trace": traces}


# ---------------------------------------------------------------------------
# NODE 5: Tool Execution
# ---------------------------------------------------------------------------
async def node_tool_execution(state: GraphState) -> dict:
    if not state.get("requires_tools"):
        traces = _trace(state, "tool_execution", "skipped", 0,
                        output_meta={"reason": "no tools required"})
        return {"tools_performed": False, "tool_calls": [], "execution_trace": traces}

    start = time.monotonic()
    try:
        from app.ai.tools.registry import get_tool_registry
        tool_registry = get_tool_registry()
        query = state.get("input_text", "")
        tool_calls = await tool_registry.execute_for_query(query)
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(
            state, "tool_execution", "success", duration_ms,
            output_meta={"tools_called": [t["tool_name"] for t in tool_calls]},
        )
        return {"tool_calls": tool_calls, "tools_performed": True, "execution_trace": traces}
    except Exception as e:
        duration_ms = int((time.monotonic() - start) * 1000)
        logger.warning("Tool execution failed", error=str(e))
        traces = _trace(state, "tool_execution", "error", duration_ms, error=str(e))
        return {"tools_performed": False, "tool_calls": [], "execution_trace": traces}


# ---------------------------------------------------------------------------
# NODE 6: Model Inference
# ---------------------------------------------------------------------------
async def node_model_inference(state: GraphState) -> dict:
    start = time.monotonic()
    provider_name = state.get("primary_provider", "ollama")
    fallback = state.get("fallback_provider")

    # Build context-enriched prompt
    prompt = _build_prompt(state)
    system_prompt = _build_system_prompt(state)

    provider = select_provider_with_fallback(provider_name, [fallback] if fallback else [])

    if provider is None:
        duration_ms = int((time.monotonic() - start) * 1000)
        if provider_name == "gemini" and not settings.is_gemini_available:
            error_message = (
                "Gemini inference requires GEMINI_API_KEY. Add it to backend/.env "
                "or configure an available Ollama provider."
            )
        else:
            error_message = (
                "No AI providers are available. Start Ollama or configure GEMINI_API_KEY."
            )
        traces = _trace(state, "model_inference", "error", duration_ms,
                        error=error_message)
        is_escalation = state.get("escalation_count", 0) > 0
        if is_escalation:
            traces.extend(_trace(
                state,
                "escalation_provider",
                "error",
                duration_ms,
                input_meta={"provider": provider_name},
                error=error_message,
            ))
        return {
            "status": "error",
            "error_message": error_message,
            "error_node": "model_inference",
            "escalation_failed": is_escalation,
            "execution_trace": traces,
        }

    try:
        max_tokens = min(
            state.get("max_tokens") or 2048,
            settings.max_token_budget - state.get("total_tokens", 0)
        )
        response = await provider.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max(max_tokens, 256),
        )
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(
            state, "model_inference", "success", duration_ms,
            input_meta={"provider": provider.provider_name, "model": provider.model_name},
            output_meta={
                "tokens": response.total_tokens,
                "cost_estimated": response.cost_estimated,
                "cost_is_estimate": response.cost_is_estimate,
            },
        )
        if state.get("escalation_count", 0) > 0:
            traces.extend(_trace(
                state,
                "escalation_provider",
                "success",
                duration_ms,
                input_meta={"provider": response.provider, "model": response.model},
            ))
        # Accumulate totals
        prev_tokens = state.get("total_tokens", 0) or 0
        prev_cost = state.get("total_cost", 0.0) or 0.0
        return {
            "model_response": response.text,
            "model_provider_used": response.provider,
            "model_name_used": response.model,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "total_tokens": prev_tokens + response.total_tokens,
            "inference_latency_ms": duration_ms,
            "cost_estimated": response.cost_estimated,
            "cost_is_estimate": response.cost_is_estimate,
            "total_cost": prev_cost + response.cost_estimated,
            "execution_trace": traces,
        }
    except Exception as e:
        duration_ms = int((time.monotonic() - start) * 1000)
        error_detail = str(e).strip() or type(e).__name__
        logger.error(
            "Model inference failed",
            error=error_detail,
            error_type=type(e).__name__,
            provider=provider_name,
        )
        traces = _trace(state, "model_inference", "error", duration_ms, error=error_detail)
        is_escalation = state.get("escalation_count", 0) > 0
        # Try fallback if available
        if fallback and fallback != provider_name and not is_escalation:
            fb_provider = get_provider_registry().get(fallback)
            if fb_provider:
                try:
                    response = await fb_provider.generate(prompt=prompt, system_prompt=system_prompt)
                    fb_duration_ms = int((time.monotonic() - start) * 1000)
                    traces = _trace(
                        state, "model_inference", "success", fb_duration_ms,
                        input_meta={"provider": fb_provider.provider_name, "fallback_used": True},
                        output_meta={"tokens": response.total_tokens},
                    )
                    prev_tokens = state.get("total_tokens", 0) or 0
                    prev_cost = state.get("total_cost", 0.0) or 0.0
                    return {
                        "model_response": response.text,
                        "model_provider_used": response.provider,
                        "model_name_used": response.model,
                        "input_tokens": response.input_tokens,
                        "output_tokens": response.output_tokens,
                        "total_tokens": prev_tokens + response.total_tokens,
                        "inference_latency_ms": fb_duration_ms,
                        "cost_estimated": response.cost_estimated,
                        "cost_is_estimate": response.cost_is_estimate,
                        "total_cost": prev_cost + response.cost_estimated,
                        "execution_trace": traces,
                    }
                except Exception as fb_e:
                    fallback_error = str(fb_e).strip() or type(fb_e).__name__
                    traces = _trace(state, "model_inference", "error", duration_ms,
                                    error=f"Fallback also failed: {fallback_error}")

        if is_escalation:
            traces.extend(_trace(
                state,
                "escalation_provider",
                "error",
                duration_ms,
                input_meta={"provider": provider_name},
                error=error_detail,
            ))
        return {
            "status": "error",
            "error_message": f"Inference failed: {error_detail}",
            "error_node": "model_inference",
            "escalation_failed": is_escalation,
            "execution_trace": traces,
        }


# ---------------------------------------------------------------------------
# NODE 7: Confidence Evaluation
# ---------------------------------------------------------------------------
async def node_confidence_evaluation(state: GraphState) -> dict:
    start = time.monotonic()
    try:
        confidence, signals = calculate_confidence(state)
        threshold = settings.default_confidence_threshold
        decision = "ACCEPT" if confidence + 1e-9 >= threshold else "ESCALATE"

        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(
            state, "confidence_evaluation", "success", duration_ms,
            output_meta={"score": round(confidence, 4), "decision": decision, "signals": signals},
        )
        return {
            "confidence_score": confidence,
            "confidence_signals": signals,
            "confidence_decision": decision,
            "execution_trace": traces,
        }
    except Exception as e:
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(state, "confidence_evaluation", "error", duration_ms, error=str(e))
        return {
            "confidence_score": 0.5,
            "confidence_signals": {},
            "confidence_decision": "ACCEPT",  # Don't block on evaluation failure
            "execution_trace": traces,
        }


# ---------------------------------------------------------------------------
# NODE 8: Verification
# ---------------------------------------------------------------------------
async def node_verification(state: GraphState) -> dict:
    if not state.get("requires_verification"):
        traces = _trace(state, "verification", "skipped", 0,
                        output_meta={"reason": "verification not required"})
        return {"verification_performed": False, "execution_trace": traces}

    start = time.monotonic()
    try:
        # Use Gemini (or fallback) to independently verify the response
        from app.ai.verification.verifier import verify_response
        agreement, verification_text = await asyncio.wait_for(
            verify_response(
                question=state.get("input_text", ""),
                original_response=state.get("model_response", ""),
            ),
            timeout=5,
        )
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(
            state, "verification", "success", duration_ms,
            output_meta={"agreement": agreement},
        )
        return {
            "verification_agreement": agreement,
            "verification_response": verification_text,
            "verification_performed": True,
            "execution_trace": traces,
        }
    except Exception as e:
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(state, "verification", "error", duration_ms, error=str(e))
        return {
            "verification_performed": False,
            "verification_agreement": None,
            "execution_trace": traces,
        }


# ---------------------------------------------------------------------------
# NODE 9: Escalation
# ---------------------------------------------------------------------------
async def node_escalation(state: GraphState) -> dict:
    start = time.monotonic()
    max_escalations = min(settings.max_escalation_attempts, 2)
    current_count = state.get("escalation_count") or 0
    if current_count >= max_escalations:
        duration_ms = int((time.monotonic() - start) * 1000)
        traces = _trace(
            state,
            "escalation",
            "skipped",
            duration_ms,
            output_meta={"reason": "maximum escalation attempts reached", "escalation_count": current_count},
        )
        return {
            "confidence_decision": "ACCEPT",
            "execution_trace": traces,
        }

    escalation_count = current_count + 1
    reasons = list(state.get("escalation_reasons") or [])
    reasons.append(
        f"Escalation #{escalation_count}: confidence={state.get('confidence_score', 0):.2f} "
        f"below threshold={settings.default_confidence_threshold}"
    )
    logger.info("Escalating inference", count=escalation_count, reasons=reasons)

    duration_ms = int((time.monotonic() - start) * 1000)
    traces = _trace(
        state, "escalation", "pending", duration_ms,
        output_meta={
            "escalation_count": escalation_count,
            "provider": "gemini",
            "attempt_status": "started",
            "reasons": reasons,
        },
    )
    # Escalation changes the provider, not the classifier's original label.
    return {
        "escalation_count": escalation_count,
        "escalation_reasons": reasons,
        "requires_verification": True,
        "primary_provider": "gemini",  # Escalate to Gemini
        "primary_model": settings.gemini_model,
        "fallback_provider": None,
        "execution_trace": traces,
    }


# ---------------------------------------------------------------------------
# NODE 10: Final Response Assembly
# ---------------------------------------------------------------------------
async def node_final_response(state: GraphState) -> dict:
    start = time.monotonic()
    response = state.get("model_response", "")

    # Append source citations if retrieval was performed
    chunks = state.get("retrieved_chunks", [])
    if chunks and state.get("retrieval_performed"):
        sources = set()
        for c in chunks:
            if c.get("source"):
                sources.add(c["source"])
        if sources:
            response += "\n\n**Sources:** " + ", ".join(sorted(sources))

    conf = state.get("confidence_score")
    escalation_failed = state.get("escalation_failed", False)
    has_response = bool(response.strip())
    if has_response and escalation_failed:
        response += (
            "\n\n*Unverified fallback response: escalation failed."
        )
        if conf is not None and conf < settings.default_confidence_threshold:
            response += (
                f" Confidence {conf:.1%} is below the "
                f"{settings.default_confidence_threshold:.0%} threshold."
            )
        else:
            response += " This response could not be verified."
        response += " Escalation failed; showing the initial response as a fallback."
    elif (
        conf is not None
        and conf < 0.5
        and state.get("escalation_count", 0) >= settings.max_escalation_attempts
    ):
        response += (
            f"\n\n[Low confidence ({conf:.0%}); the system could not verify this response.]"
        )

    # Compute total latency
    start_ms = state.get("start_time_ms", time.monotonic() * 1000)
    total_latency = int(time.monotonic() * 1000 - start_ms)

    duration_ms = int((time.monotonic() - start) * 1000)
    final_status = (
        "error"
        if state.get("status") == "error" and not has_response
        else "uncertain"
        if has_response and escalation_failed
        else "success"
    )
    traces = _trace(
        state, "final_response", "success", duration_ms,
        output_meta={
            "response_length": len(response),
            "confidence": conf,
            "status": final_status,
            "total_latency_ms": total_latency,
        },
    )
    return {
        "final_response": response,
        "status": final_status,
        "total_latency_ms": total_latency,
        "execution_trace": traces,
    }


# ---------------------------------------------------------------------------
# NODE 11: Metrics Logging
# ---------------------------------------------------------------------------
async def node_metrics_logging(state: GraphState) -> dict:
    start = time.monotonic()
    # Metrics are persisted by the inference service after graph completion
    # This node just traces the final metrics for visibility
    duration_ms = int((time.monotonic() - start) * 1000)
    traces = _trace(
        state, "metrics_logging", "success", duration_ms,
        output_meta={
            "total_tokens": state.get("total_tokens", 0),
            "total_cost": state.get("total_cost", 0.0),
            "confidence": state.get("confidence_score"),
            "strategy": state.get("strategy"),
            "status": state.get("status"),
            "escalation_count": state.get("escalation_count", 0),
            "inference_latency_ms": state.get("inference_latency_ms"),
            "total_latency_ms": state.get("total_latency_ms"),
        },
    )
    return {"execution_trace": traces}


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------
def _build_system_prompt(state: GraphState) -> str:
    base = (
        "You are NeuroRoute, a highly capable AI assistant. "
        "Provide accurate, well-structured, and concise responses. "
        "If you are uncertain, say so explicitly rather than guessing."
    )
    tool_outputs = state.get("tool_calls", [])
    if tool_outputs:
        tool_results = "\n".join(
            f"- {t['tool_name']}: {t.get('output', 'no output')}"
            for t in tool_outputs if t.get("success")
        )
        base += f"\n\nTool results available:\n{tool_results}"
    return base


def _build_prompt(state: GraphState) -> str:
    query = state.get("input_text", "")
    chunks = state.get("retrieved_chunks", [])

    if chunks and state.get("retrieval_performed"):
        context_parts = []
        for i, chunk in enumerate(chunks[:5]):
            context_parts.append(
                f"[Source {i+1}: {chunk.get('source', 'unknown')}]\n{chunk.get('text', '')}"
            )
        context = "\n\n".join(context_parts)
        return (
            f"Use the following retrieved context to answer the question.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {query}\n\n"
            "Answer based primarily on the provided context. "
            "Cite sources when referencing specific information."
        )

    return query
