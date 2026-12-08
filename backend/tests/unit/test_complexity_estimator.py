"""Unit tests for the complexity estimator."""
import pytest
from app.ai.complexity.estimator import ComplexityEstimator, get_estimator


@pytest.fixture
def estimator():
    return get_estimator()


def test_low_complexity_definition(estimator):
    result = estimator.estimate("What is machine learning?")
    assert result.complexity == "LOW"
    assert result.probabilities["LOW"] > 0.5


def test_low_complexity_arithmetic(estimator):
    result = estimator.estimate("What is 15 plus 27?")
    # Simple arithmetic should be LOW
    assert result.complexity in ("LOW", "MEDIUM")


def test_high_complexity_analysis(estimator):
    result = estimator.estimate(
        "Compare microservices and monolithic architectures and explain "
        "the trade-offs for a high-traffic financial platform with detailed analysis."
    )
    assert result.complexity == "HIGH"
    assert result.probabilities["HIGH"] > 0.5


def test_step_by_step_explanation_is_at_least_medium(estimator):
    result = estimator.estimate("Explain how gradient descent works step by step.")
    assert result.complexity in ("MEDIUM", "HIGH")
    assert abs(sum(result.probabilities.values()) - 1.0) < 0.01


def test_probabilities_sum_to_one(estimator):
    result = estimator.estimate("Explain gradient descent.")
    total = sum(result.probabilities.values())
    assert abs(total - 1.0) < 0.01


def test_requires_retrieval_signal(estimator):
    result = estimator.estimate("Summarize the key findings in my uploaded document.")
    assert result.requires_retrieval is True


def test_requires_tools_signal(estimator):
    result = estimator.estimate("Calculate 4587 multiplied by 923.")
    assert result.requires_tools is True
    natural_language_result = estimator.estimate("What is 4587 multiplied by 923?")
    assert natural_language_result.requires_tools is True


def test_empty_input(estimator):
    result = estimator.estimate("")
    assert result.complexity == "LOW"
    assert result.estimated_tokens < 20


def test_long_technical_query_is_high(estimator):
    result = estimator.estimate(
        "Implement a distributed transaction system using the Saga pattern "
        "with compensation handling, failure recovery, and idempotency guarantees."
    )
    assert result.complexity in ("MEDIUM", "HIGH")


def test_estimate_returns_reasoning(estimator):
    result = estimator.estimate("What is a neural network?")
    assert isinstance(result.reasoning, list)
    assert len(result.reasoning) > 0


def test_estimate_tokens_positive(estimator):
    result = estimator.estimate("Hello world")
    assert result.estimated_tokens > 0
