"""Unit tests for the confidence scoring module."""
import pytest
from app.ai.confidence.scorer import calculate_confidence, WEIGHTS


def _base_state(**overrides):
    state = {
        "complexity": "MEDIUM",
        "complexity_probabilities": {"LOW": 0.1, "MEDIUM": 0.8, "HIGH": 0.1},
        "retrieval_performed": False,
        "retrieved_chunks": [],
        "model_response": "This is a comprehensive answer about the topic. " * 10,
        "verification_performed": False,
        "verification_agreement": None,
        "requires_verification": False,
        "tool_calls": [],
    }
    state.update(overrides)
    return state


def test_confidence_in_range():
    score, signals = calculate_confidence(_base_state())
    assert 0.0 <= score <= 1.0


def test_all_signals_present():
    _, signals = calculate_confidence(_base_state())
    for key in WEIGHTS:
        assert key in signals


def test_high_quality_response_scores_well():
    state = _base_state(
        model_response="Detailed answer. " * 50,
        complexity_probabilities={"LOW": 0.05, "MEDIUM": 0.90, "HIGH": 0.05},
    )
    score, _ = calculate_confidence(state)
    assert score > 0.6


def test_empty_response_scores_low():
    state = _base_state(model_response="")
    score, _ = calculate_confidence(state)
    assert score < 0.7


def test_good_verification_agreement_boosts_score():
    state_no_verify = _base_state(verification_agreement=None, requires_verification=False)
    state_with_verify = _base_state(
        verification_agreement=0.95,
        verification_performed=True,
        requires_verification=True,
    )
    score_no, _ = calculate_confidence(state_no_verify)
    score_with, _ = calculate_confidence(state_with_verify)
    assert score_with >= score_no


def test_weights_sum_to_one():
    total = sum(WEIGHTS.values())
    assert abs(total - 1.0) < 0.001


def test_retrieval_relevance_included():
    state = _base_state(
        retrieval_performed=True,
        retrieved_chunks=[
            {"text": "Machine learning is a subset of AI.", "relevance_score": 0.9, "source": "doc1"},
            {"text": "Deep learning uses neural networks.", "relevance_score": 0.85, "source": "doc1"},
        ],
        model_response="Machine learning is a subset of AI and uses neural networks.",
    )
    score, signals = calculate_confidence(state)
    assert signals["retrieval_relevance"] > 0.8
