"""Unit tests for the model router."""
import pytest
from app.ai.routing.router import ModelRouter
from app.ai.complexity.estimator import ComplexityEstimate


def _estimate(complexity, requires_retrieval=False, requires_tools=False, requires_verification=False):
    return ComplexityEstimate(
        complexity=complexity,
        probabilities={"LOW": 0.1, "MEDIUM": 0.1, "HIGH": 0.1},
        estimated_tokens=500,
        requires_retrieval=requires_retrieval,
        requires_tools=requires_tools,
        requires_verification=requires_verification,
        reasoning=["test"],
    )


@pytest.fixture
def router():
    return ModelRouter()


def test_low_complexity_routes_to_local(router):
    decision = router.route(_estimate("LOW"), available_providers=["ollama", "gemini"])
    assert decision.primary_provider == "ollama"
    assert decision.strategy == "DIRECT_LOCAL"


def test_low_complexity_with_retrieval(router):
    decision = router.route(_estimate("LOW", requires_retrieval=True), available_providers=["ollama", "gemini"])
    assert decision.strategy == "RAG_LOCAL"


def test_low_complexity_uses_labeled_gemini_fallback_without_ollama(router):
    decision = router.route(_estimate("LOW"), available_providers=["gemini"])
    assert decision.primary_provider == "gemini"
    assert decision.strategy == "LOW_REMOTE_FALLBACK"


def test_medium_complexity_routes_to_gemini(router):
    decision = router.route(_estimate("MEDIUM"), available_providers=["ollama", "gemini"])
    assert decision.primary_provider == "gemini"
    assert "MEDIUM" in decision.strategy or "DIRECT" in decision.strategy


def test_high_complexity_routes_to_gemini(router):
    decision = router.route(_estimate("HIGH"), available_providers=["ollama", "gemini"])
    assert decision.primary_provider == "gemini"
    assert "ADVANCED" in decision.strategy


def test_high_complexity_degrades_to_labeled_local_fallback(router):
    decision = router.route(_estimate("HIGH"), available_providers=["ollama"])
    assert decision.primary_provider == "ollama"
    assert decision.strategy == "ADVANCED_LOCAL_FALLBACK"
    assert decision.strategy != "DIRECT_LOCAL"


def test_high_complexity_with_retrieval_uses_high_rag_strategy(router):
    decision = router.route(
        _estimate("HIGH", requires_retrieval=True),
        available_providers=["ollama", "gemini"],
    )
    assert decision.primary_provider == "gemini"
    assert decision.strategy == "RAG_ADVANCED"
    assert decision.use_retrieval is True


def test_medium_complexity_gemini_unavailable_is_labeled_fallback(router):
    decision = router.route(_estimate("MEDIUM"), available_providers=["ollama"])
    assert decision.primary_provider == "ollama"
    assert decision.strategy == "MEDIUM_LOCAL_FALLBACK"


def test_fallback_when_gemini_unavailable(router):
    decision = router.route(_estimate("MEDIUM"), available_providers=["ollama"])
    assert decision.primary_provider == "ollama"


def test_fallback_when_all_unavailable(router):
    decision = router.route(_estimate("HIGH"), available_providers=[])
    assert decision.strategy == "FALLBACK_ONLY"


def test_budget_tight_routes_local(router):
    decision = router.route(_estimate("HIGH"), max_cost=0.001, available_providers=["ollama", "gemini"])
    assert decision.strategy == "BUDGET_CONSTRAINED"
    assert decision.budget_limited is True


def test_routing_decision_has_rationale(router):
    decision = router.route(_estimate("MEDIUM"), available_providers=["gemini"])
    assert len(decision.rationale) > 0


def test_verification_flagged_for_high(router):
    decision = router.route(
        _estimate("HIGH", requires_verification=True),
        available_providers=["gemini"],
    )
    assert decision.use_verification is True
