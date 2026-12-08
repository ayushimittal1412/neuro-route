"""
Complexity estimator — ML-based inference module.
Loads the trained sklearn pipeline from ml/artifacts/ and runs predictions.
Falls back to rule-based heuristics if model artifacts are unavailable.
"""
import re
import pickle
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from app.core.logging import get_logger

logger = get_logger(__name__)


class EngineeredFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, feature_names: list[str]):
        self.feature_names = feature_names

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.feature_names].values.astype(float)
        return np.array([[row.get(f, 0) for f in self.feature_names] for row in X], dtype=float)


class QueryExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X["query"].tolist()
        return [row["query"] for row in X]

ARTIFACTS_DIR = Path(__file__).parent.parent.parent.parent / "ml" / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "complexity_model.pkl"
ENCODER_PATH = ARTIFACTS_DIR / "label_encoder.pkl"

TECHNICAL_TERMS = {
    "algorithm", "neural", "database", "distributed", "architecture", "api", "protocol",
    "compiler", "async", "cache", "latency", "throughput", "ml", "ai", "gradient",
    "tensor", "vector", "matrix", "schema", "query", "thread", "process", "kubernetes",
    "microservice", "transformer", "embedding", "backpropagation", "consensus",
    "cryptography", "authentication", "concurrency", "parallelism", "optimization",
}

ACTION_VERBS_COMPLEX = {
    "analyze", "compare", "evaluate", "design", "implement", "debug", "optimize",
    "synthesize", "prove", "derive", "investigate", "model", "predict", "forecast",
    "explain", "step by step", "walk through",
}

RETRIEVAL_SIGNALS = {
    "uploaded", "document", "paper", "pdf", "file", "csv", "attachment",
    "current", "latest", "today", "recent", "news", "report", "provided",
}

TOOL_SIGNALS = {
    "calculate", "compute", "run", "execute", "code", "script", "analyze data",
    "csv", "spreadsheet", "chart", "plot", "statistics",
}


@dataclass
class ComplexityEstimate:
    complexity: str
    probabilities: dict[str, float]
    estimated_tokens: int
    requires_retrieval: bool
    requires_tools: bool
    requires_verification: bool
    reasoning: list[str]
    model_used: str = "ml_classifier"  # "ml_classifier" or "rule_based"


class ComplexityEstimator:
    """
    Wraps the trained sklearn pipeline.
    If the model file is missing, falls back to a documented rule-based estimator
    and logs a warning so the absence is visible.
    """

    def __init__(self):
        self._pipeline = None
        self._label_encoder = None
        self._model_available = False
        self._load_model()

    def _load_model(self) -> None:
        try:
            if MODEL_PATH.exists() and ENCODER_PATH.exists():
                with open(MODEL_PATH, "rb") as f:
                    self._pipeline = pickle.load(f)
                with open(ENCODER_PATH, "rb") as f:
                    self._label_encoder = pickle.load(f)
                self._model_available = True
                logger.info("Complexity classifier loaded from artifacts.")
            else:
                logger.warning(
                    "Complexity model artifacts not found. Using rule-based fallback. "
                    "Run ml/scripts/generate_dataset.py and ml/scripts/train_classifier.py."
                )
        except Exception as e:
            logger.error("Failed to load complexity model", error=str(e))

    def _extract_features(self, query: str) -> dict:
        """Extract numeric features matching those used during training."""
        words = query.split()
        sentences = [s.strip() for s in re.split(r'[.!?]', query) if s.strip()]
        tech_count = sum(1 for t in TECHNICAL_TERMS if t.lower() in query.lower())
        has_math = bool(re.search(
            r'[\+\-\*\/\=\^]|\d+\s*[\+\-\*\/]\s*\d+|calculate|compute|equation|formula|\bmath\b|'
            r'\b(?:multiply|multiplied|multiplication|times|divide|divided|division|plus|minus)\b',
            query, re.I
        ))
        has_code = bool(re.search(
            r'\bdef \b|\bclass \b|\bimport \b|\bfunction\b|\{.*\}|\(\)|implement|debug|script',
            query, re.I
        ))
        return {
            "query": query,
            "query_length": len(query),
            "word_count": len(words),
            "sentence_count": max(1, len(sentences)),
            "has_math": int(has_math),
            "has_code": int(has_code),
            "technical_density": round(tech_count / max(len(words), 1), 4),
            "avg_word_length": round(sum(len(w) for w in words) / max(len(words), 1), 2),
            "question_count": query.count("?"),
            "requires_retrieval": int(any(s in query.lower() for s in RETRIEVAL_SIGNALS)),
            "requires_tools": int(has_math or has_code or any(s in query.lower() for s in TOOL_SIGNALS)),
            "requires_reasoning": int(any(v in query.lower() for v in ACTION_VERBS_COMPLEX)),
        }

    def _rule_based_estimate(self, query: str, features: dict) -> ComplexityEstimate:
        """
        Deterministic fallback when the ML model is unavailable.
        Rules are explicitly documented and transparent.
        """
        word_count = features["word_count"]
        has_code = features["has_code"]
        tech_density = features["technical_density"]
        requires_reasoning = features["requires_reasoning"]
        requires_retrieval = features["requires_retrieval"]
        has_math = features["has_math"]

        reasoning = []
        score = 0

        if word_count > 50:
            score += 2
            reasoning.append(f"Long query ({word_count} words)")
        elif word_count > 20:
            score += 1
            reasoning.append(f"Medium query ({word_count} words)")

        if has_code:
            score += 2
            reasoning.append("Contains code or programming constructs")

        if tech_density > 0.1:
            score += 2
            reasoning.append(f"High technical density ({tech_density:.2f})")
        elif tech_density > 0.04:
            score += 1

        if requires_reasoning:
            score += 2
            reasoning.append("Requires multi-step reasoning")

        if requires_retrieval:
            score += 1
            reasoning.append("References external documents or current information")

        if has_math and word_count > 10:
            score += 1
            reasoning.append("Mathematical computation required")

        # Map score to complexity
        if score >= 5:
            complexity = "HIGH"
            probs = {"LOW": 0.05, "MEDIUM": 0.20, "HIGH": 0.75}
        elif score >= 2:
            complexity = "MEDIUM"
            probs = {"LOW": 0.20, "MEDIUM": 0.65, "HIGH": 0.15}
        else:
            complexity = "LOW"
            probs = {"LOW": 0.75, "MEDIUM": 0.20, "HIGH": 0.05}

        if not reasoning:
            reasoning.append("Simple factual or definitional query")

        estimated_tokens = min(word_count * 8, 4000) + (500 if complexity == "HIGH" else 200)

        return ComplexityEstimate(
            complexity=complexity,
            probabilities=probs,
            estimated_tokens=estimated_tokens,
            requires_retrieval=bool(features["requires_retrieval"]),
            requires_tools=bool(features["requires_tools"]),
            requires_verification=complexity == "HIGH",
            reasoning=reasoning,
            model_used="rule_based",
        )

    def estimate(self, query: str) -> ComplexityEstimate:
        """Main entry point — returns a ComplexityEstimate for the query."""
        if not query or not query.strip():
            return ComplexityEstimate(
                complexity="LOW",
                probabilities={"LOW": 0.95, "MEDIUM": 0.04, "HIGH": 0.01},
                estimated_tokens=10,
                requires_retrieval=False,
                requires_tools=False,
                requires_verification=False,
                reasoning=["Empty or trivial input"],
                model_used="rule_based",
            )

        features = self._extract_features(query)

        if not self._model_available:
            return self._rule_based_estimate(query, features)

        try:
            import pandas as pd
            X = pd.DataFrame([features])
            proba = self._pipeline.predict_proba(X)[0]
            class_names = self._label_encoder.classes_  # alphabetical: HIGH, LOW, MEDIUM
            prob_dict = {name: round(float(p), 4) for name, p in zip(class_names, proba)}
            predicted_idx = int(proba.argmax())
            complexity = class_names[predicted_idx]

            # Resolve low-confidence borderline predictions with the engineered
            # reasoning signal instead of silently treating multi-step explanations
            # as trivial definitions.
            predicted_confidence = float(proba[predicted_idx])
            if (
                complexity == "LOW"
                and features["requires_reasoning"]
                and features["word_count"] >= 7
                and predicted_confidence < 0.80
                and not features["requires_retrieval"]
            ):
                complexity = "MEDIUM"
                prob_dict = {
                    "LOW": round(prob_dict.get("LOW", 0.0) * 0.60, 4),
                    "MEDIUM": round(max(prob_dict.get("MEDIUM", 0.0), 0.55), 4),
                    "HIGH": round(prob_dict.get("HIGH", 0.0), 4),
                }
                total = sum(prob_dict.values())
                prob_dict = {name: round(value / total, 4) for name, value in prob_dict.items()}

            # Build reasoning from feature signals
            reasoning = []
            if features["requires_reasoning"]:
                reasoning.append("Multi-step reasoning detected")
            if features["has_code"]:
                reasoning.append("Code constructs or implementation task")
            if features["technical_density"] > 0.05:
                reasoning.append(f"Technical query (density={features['technical_density']:.2f})")
            if features["requires_retrieval"]:
                reasoning.append("References external documents or data")
            if features["has_math"]:
                reasoning.append("Mathematical operations detected")
            if features["word_count"] > 40:
                reasoning.append(f"Detailed query ({features['word_count']} words)")
            if not reasoning:
                reasoning.append(f"Classified as {complexity} with confidence {max(proba):.2f}")

            estimated_tokens = min(features["word_count"] * 8, 4000) + (
                500 if complexity == "HIGH" else 200 if complexity == "MEDIUM" else 50
            )

            return ComplexityEstimate(
                complexity=complexity,
                probabilities=prob_dict,
                estimated_tokens=estimated_tokens,
                requires_retrieval=bool(features["requires_retrieval"]),
                requires_tools=bool(features["requires_tools"]),
                requires_verification=complexity == "HIGH" or prob_dict.get("HIGH", 0) > 0.4,
                reasoning=reasoning,
                model_used="ml_classifier",
            )
        except Exception as e:
            logger.error("ML estimation failed; falling back to rules", error=str(e))
            return self._rule_based_estimate(query, features)


# Module-level singleton
_estimator: Optional[ComplexityEstimator] = None


def get_estimator() -> ComplexityEstimator:
    global _estimator
    if _estimator is None:
        _estimator = ComplexityEstimator()
    return _estimator
