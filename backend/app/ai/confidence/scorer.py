"""
Multi-signal confidence scorer.
Confidence is an estimate of reliability, NOT a guarantee of correctness.

Signals and weights:
  classifier_confidence (0.20): probability of predicted complexity class
  retrieval_relevance   (0.20): mean cosine score of retrieved chunks
  source_coverage       (0.15): fraction of response text grounded in sources
  verification_agreement(0.25): agreement between primary and verification model
  tool_success          (0.10): whether all tool calls succeeded
  output_quality        (0.10): length/structure heuristic of the response
"""
from typing import Any


WEIGHTS = {
    "classifier_confidence": 0.20,
    "retrieval_relevance":   0.20,
    "source_coverage":       0.15,
    "verification_agreement":0.25,
    "tool_success":          0.10,
    "output_quality":        0.10,
}


def calculate_confidence(state: dict) -> tuple[float, dict[str, float]]:
    """
    Returns (overall_score, signal_dict).
    overall_score is clamped to [0.0, 1.0].
    """
    signals: dict[str, float] = {}

    # 1. Classifier confidence
    probs = state.get("complexity_probabilities") or {}
    complexity = state.get("complexity", "MEDIUM")
    classifier_conf = probs.get(complexity, 0.5)
    signals["classifier_confidence"] = float(classifier_conf)

    # 2. Retrieval relevance
    if state.get("retrieval_performed") and state.get("retrieved_chunks"):
        scores = [c.get("relevance_score", 0.5) for c in state["retrieved_chunks"]]
        signals["retrieval_relevance"] = float(sum(scores) / len(scores)) if scores else 0.5
    else:
        # No retrieval needed → neutral score
        signals["retrieval_relevance"] = 0.75

    # 3. Source coverage
    response = state.get("model_response", "")
    chunks = state.get("retrieved_chunks", [])
    if chunks and response:
        # Rough heuristic: check what fraction of chunk text appears as n-grams in response
        coverage_scores = []
        for chunk in chunks[:5]:
            chunk_text = chunk.get("text", "")
            if not chunk_text:
                continue
            chunk_words = set(chunk_text.lower().split())
            response_words = set(response.lower().split())
            overlap = len(chunk_words & response_words) / max(len(chunk_words), 1)
            coverage_scores.append(min(overlap * 3, 1.0))  # scale up sparse overlap
        signals["source_coverage"] = float(sum(coverage_scores) / len(coverage_scores)) if coverage_scores else 0.6
    else:
        signals["source_coverage"] = 0.7  # neutral when no retrieval

    # 4. Verification agreement
    agreement = state.get("verification_agreement")
    if agreement is not None:
        signals["verification_agreement"] = float(agreement)
    elif state.get("verification_performed") is False and not state.get("requires_verification"):
        signals["verification_agreement"] = 0.75  # not needed → neutral
    else:
        signals["verification_agreement"] = 0.5   # ran but no result

    # 5. Tool success
    tool_calls = state.get("tool_calls") or []
    if tool_calls:
        successes = sum(1 for t in tool_calls if t.get("success"))
        signals["tool_success"] = successes / len(tool_calls)
    else:
        signals["tool_success"] = 0.75  # no tools needed → neutral

    # 6. Output quality
    response_length = len(response.split()) if response else 0
    complexity = state.get("complexity", "MEDIUM")
    # Expected minimum words by complexity
    min_words = {"LOW": 20, "MEDIUM": 60, "HIGH": 100}.get(complexity, 60)
    if response_length >= min_words * 2:
        quality = 1.0
    elif response_length >= min_words:
        quality = 0.75
    elif response_length > 10:
        quality = 0.5
    else:
        quality = 0.2
    signals["output_quality"] = quality

    # Weighted sum
    score = sum(WEIGHTS[k] * signals[k] for k in WEIGHTS)
    score = max(0.0, min(1.0, score))

    # Round signals for readability
    signals = {k: round(v, 4) for k, v in signals.items()}

    return round(score, 4), signals
