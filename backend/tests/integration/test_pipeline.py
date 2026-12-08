"""
Integration tests for the LangGraph inference pipeline.
These tests run the full graph with mocked providers to avoid API calls.
"""
import pytest
import asyncio
import httpx
from unittest.mock import AsyncMock, patch, MagicMock
from app.ai.orchestration.pipeline import run_inference
from app.ai.providers.base import ModelResponse
from app.ai.complexity.estimator import ComplexityEstimate
from app.ai.orchestration.nodes import node_confidence_evaluation, node_model_inference


MOCK_RESPONSE = ModelResponse(
    text="Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
    model="mock-model",
    provider="mock",
    input_tokens=50,
    output_tokens=30,
    total_tokens=80,
    latency_ms=100,
    cost_estimated=0.01,
    cost_is_estimate=True,
)


@pytest.fixture
def mock_provider():
    provider = MagicMock()
    provider.provider_name = "mock"
    provider.model_name = "mock-model"
    provider._available = True
    provider.generate = AsyncMock(return_value=MOCK_RESPONSE)
    return provider


@pytest.mark.asyncio
async def test_pipeline_low_complexity():
    """A simple query should complete without escalation."""
    with patch(
        "app.ai.orchestration.nodes.select_provider_with_fallback",
        return_value=MagicMock(
            provider_name="mock",
            model_name="mock-model",
            _available=True,
            generate=AsyncMock(return_value=MOCK_RESPONSE),
        ),
    ):
        result = await run_inference("What is machine learning?")

    assert result.get("status") == "success"
    assert result.get("final_response") is not None
    assert len(result.get("final_response", "")) > 0
    assert result.get("complexity") in ("LOW", "MEDIUM", "HIGH")
    assert len(result.get("execution_trace", [])) > 0


@pytest.mark.asyncio
async def test_pipeline_error_on_empty_input():
    result = await run_inference("")
    assert result.get("status") == "error"
    assert result.get("error_message") is not None


@pytest.mark.asyncio
async def test_pipeline_has_execution_trace():
    with patch(
        "app.ai.orchestration.nodes.select_provider_with_fallback",
        return_value=MagicMock(
            provider_name="mock",
            model_name="mock-model",
            _available=True,
            generate=AsyncMock(return_value=MOCK_RESPONSE),
        ),
    ):
        result = await run_inference("What is 2 + 2?")

    trace = result.get("execution_trace", [])
    node_names = [t["node_name"] for t in trace]
    # At minimum these nodes should have run
    assert "input_validation" in node_names
    assert "complexity_estimation" in node_names
    assert "route_generation" in node_names


@pytest.mark.asyncio
async def test_pipeline_no_provider_returns_error():
    with patch(
        "app.ai.orchestration.nodes.select_provider_with_fallback",
        return_value=None,
    ):
        result = await run_inference("What is machine learning?")

    assert result.get("status") == "error"


@pytest.mark.asyncio
async def test_failed_inference_does_not_report_default_confidence():
    provider = MagicMock(
        provider_name="ollama",
        model_name="local-model",
        generate=AsyncMock(side_effect=httpx.ReadTimeout("")),
    )
    with patch(
        "app.ai.orchestration.nodes.select_provider_with_fallback",
        return_value=provider,
    ):
        result = await run_inference("What is machine learning?")

    final_response = next(
        event for event in result["execution_trace"]
        if event["node_name"] == "final_response"
    )
    metrics = next(
        event["output_metadata"]
        for event in result["execution_trace"]
        if event["node_name"] == "metrics_logging"
    )

    assert result["status"] == "error"
    assert final_response["output_metadata"]["confidence"] is None
    assert metrics["confidence"] is None


@pytest.mark.asyncio
async def test_pipeline_calculator_query():
    """Calculator tool should be invoked for arithmetic queries."""
    with patch(
        "app.ai.orchestration.nodes.select_provider_with_fallback",
        return_value=MagicMock(
            provider_name="mock",
            model_name="mock-model",
            _available=True,
            generate=AsyncMock(return_value=MOCK_RESPONSE),
        ),
    ):
        result = await run_inference("What is 4587 multiplied by 923?")

    tool_calls = result.get("tool_calls", [])
    calc_calls = [t for t in tool_calls if t.get("tool_name") == "calculator"]
    assert calc_calls
    assert calc_calls[0]["success"] is True
    assert "4233801" in calc_calls[0]["output"]
    tool_trace = next(
        event for event in result["execution_trace"]
        if event["node_name"] == "tool_execution"
    )
    assert tool_trace["node_status"] == "success"


@pytest.mark.asyncio
async def test_confidence_below_threshold_triggers_escalation():
    with patch(
        "app.ai.orchestration.nodes.calculate_confidence",
        return_value=(0.683, {"test_signal": 0.683}),
    ):
        result = await node_confidence_evaluation(
            {"execution_trace": [], "complexity": "HIGH"}
        )

    assert result["confidence_score"] == 0.683
    assert result["confidence_decision"] == "ESCALATE"


@pytest.mark.asyncio
async def test_failed_gemini_escalation_preserves_local_answer_and_metrics():
    medium_complexity = ComplexityEstimate(
        complexity="MEDIUM",
        probabilities={"LOW": 0.0, "MEDIUM": 1.0, "HIGH": 0.0},
        estimated_tokens=500,
        requires_retrieval=False,
        requires_tools=False,
        requires_verification=False,
        reasoning=["forced high-complexity regression case"],
    )
    estimator = MagicMock()
    estimator.estimate.return_value = medium_complexity

    local_provider = MagicMock(
        provider_name="ollama",
        model_name="local-model",
        generate=AsyncMock(return_value=MOCK_RESPONSE),
    )
    confidence_signals = {"test_signal": 0.683}
    with (
        patch("app.ai.orchestration.nodes.get_estimator", return_value=estimator),
        patch(
            "app.ai.orchestration.nodes.select_provider_with_fallback",
            side_effect=[local_provider, None],
        ),
        patch(
            "app.ai.orchestration.nodes.calculate_confidence",
            return_value=(0.683, confidence_signals),
        ),
    ):
        result = await run_inference(
            "Explain this complex system.",
            force_strategy="DIRECT_LOCAL",
        )

    trace = result["execution_trace"]
    trace_by_name = {}
    for event in trace:
        trace_by_name.setdefault(event["node_name"], []).append(event)

    assert result["complexity"] == "MEDIUM"
    assert result["escalation_count"] == 1
    assert result["confidence_score"] == 0.683
    assert result["status"] == "uncertain"
    assert result["final_response"].startswith(MOCK_RESPONSE.text)
    assert "Unverified fallback response" in result["final_response"]
    assert "fallback" in result["final_response"]
    assert "GEMINI_API_KEY" in result["error_message"]

    assert trace_by_name["model_inference"][0]["node_status"] == "success"
    assert trace_by_name["model_inference"][1]["node_status"] == "error"
    assert trace_by_name["escalation"][0]["node_status"] == "pending"
    assert trace_by_name["escalation_provider"][0]["node_status"] == "error"
    assert trace_by_name["final_response"][0]["output_metadata"]["status"] == "uncertain"
    metrics = trace_by_name["metrics_logging"][0]["output_metadata"]
    assert metrics["status"] == "uncertain"
    assert metrics["escalation_count"] == 1
    assert metrics["total_tokens"] == MOCK_RESPONSE.total_tokens
    assert metrics["total_cost"] == MOCK_RESPONSE.cost_estimated
    assert metrics["inference_latency_ms"] is not None
    assert metrics["total_latency_ms"] == result["total_latency_ms"]


@pytest.mark.asyncio
async def test_empty_provider_exception_is_reported_by_type():
    provider = MagicMock(
        provider_name="ollama",
        model_name="local-model",
        generate=AsyncMock(side_effect=httpx.ReadTimeout("")),
    )
    with patch(
        "app.ai.orchestration.nodes.select_provider_with_fallback",
        return_value=provider,
    ):
        result = await node_model_inference(
            {
                "input_text": "Explain a timeout.",
                "primary_provider": "ollama",
                "execution_trace": [],
                "total_tokens": 0,
                "total_cost": 0.0,
            }
        )

    assert result["status"] == "error"
    assert result["error_message"] == "Inference failed: ReadTimeout"
    assert result["execution_trace"][0]["error_message"] == "ReadTimeout"


@pytest.mark.asyncio
async def test_successful_escalation_accumulates_inference_metrics():
    response = MOCK_RESPONSE
    provider = MagicMock(
        provider_name="gemini",
        model_name="gemini-test",
        generate=AsyncMock(return_value=response),
    )
    with (
        patch(
            "app.ai.orchestration.nodes.select_provider_with_fallback",
            return_value=provider,
        ),
        patch(
            "app.ai.orchestration.nodes.calculate_confidence",
            side_effect=[
                (0.683, {"test_signal": 0.683}),
                (0.9, {"test_signal": 0.9}),
            ],
        ),
        patch(
            "app.ai.verification.verifier.verify_response",
            new=AsyncMock(return_value=(0.9, "Verified")),
        ),
    ):
        result = await run_inference(
            "What is machine learning?",
            force_strategy="DIRECT_LOCAL",
        )

    trace = result["execution_trace"]
    provider_events = [event for event in trace if event["node_name"] == "escalation_provider"]
    metrics = next(
        event["output_metadata"]
        for event in trace
        if event["node_name"] == "metrics_logging"
    )
    assert result["status"] == "success"
    assert result["escalation_count"] == 1
    assert [event["node_status"] for event in provider_events] == ["success"]
    assert result["total_tokens"] == response.total_tokens * 2
    assert result["total_cost"] == response.cost_estimated * 2
    assert metrics["total_tokens"] == result["total_tokens"]
    assert metrics["total_cost"] == result["total_cost"]
    assert metrics["total_latency_ms"] == result["total_latency_ms"]
