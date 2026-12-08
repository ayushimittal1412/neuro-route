"""
Train the NeuroRoute complexity classifier.

Pipeline:
  1. Load dataset from ml/datasets/complexity_dataset.csv
  2. Split into train/val/test (60/20/20) with stratification
  3. Build feature pipeline: TF-IDF + engineered features
  4. Train Logistic Regression and Random Forest; select best by val F1
  5. Evaluate on held-out test set
  6. Save model artifacts to ml/artifacts/

Run:
  python ml/scripts/train_classifier.py
"""
import sys
import json
import pickle
from pathlib import Path

# Add backend root to path before importing application classes.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
from app.ai.complexity.estimator import EngineeredFeatureExtractor, QueryExtractor

DATASET_PATH = Path(__file__).parent.parent / "datasets" / "complexity_dataset.csv"
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)


ENGINEERED_FEATURES = [
    "query_length", "word_count", "sentence_count",
    "has_math", "has_code", "technical_density",
    "avg_word_length", "question_count",
    "requires_retrieval", "requires_tools", "requires_reasoning",
]




def load_data() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        print("Dataset not found. Run generate_dataset.py first.")
        sys.exit(1)
    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded {len(df)} examples")
    print(df["complexity_label"].value_counts())
    return df


def build_pipeline(classifier) -> Pipeline:
    """Build a full sklearn pipeline with TF-IDF + engineered features."""
    tfidf = Pipeline([
        ("extract_query", QueryExtractor()),
        ("tfidf", TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )),
    ])

    eng_features = Pipeline([
        ("extract_eng", EngineeredFeatureExtractor(ENGINEERED_FEATURES)),
        ("scale", StandardScaler()),
    ])

    combined = FeatureUnion([
        ("tfidf", tfidf),
        ("engineered", eng_features),
    ])

    return Pipeline([
        ("features", combined),
        ("classifier", classifier),
    ])


def train_and_evaluate(df: pd.DataFrame) -> tuple[Pipeline, LabelEncoder, dict]:
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["complexity_label"])

    # Stratified split: 60% train, 20% val, 20% test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        df, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval
    )

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    candidates = {
        "logistic_regression": build_pipeline(
            LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
            )
        ),
    }

    best_name = None
    best_val_f1 = -1.0
    best_pipeline = None

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        val_pred = pipeline.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        print(f"\n{name} validation macro-F1: {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_name = name
            best_pipeline = pipeline

    print(f"\nSelected: {best_name} (val macro-F1={best_val_f1:.4f})")

    # Cross-validation on train+val combined
    cv_scores = cross_val_score(best_pipeline, X_trainval, y_trainval, cv=5, scoring="f1_macro")
    print(f"5-fold CV macro-F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Test set evaluation
    test_pred = best_pipeline.predict(X_test)
    test_proba = best_pipeline.predict_proba(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred, average="macro")

    class_names = label_encoder.classes_.tolist()
    print("\n=== Test Set Results ===")
    print(f"Accuracy: {test_acc:.4f}")
    print(f"Macro F1: {test_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, test_pred, target_names=class_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, test_pred))

    evaluation = {
        "best_model": best_name,
        "val_macro_f1": round(best_val_f1, 4),
        "cv_macro_f1_mean": round(float(cv_scores.mean()), 4),
        "cv_macro_f1_std": round(float(cv_scores.std()), 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "class_names": class_names,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
    }

    return best_pipeline, label_encoder, evaluation


def save_artifacts(pipeline: Pipeline, label_encoder: LabelEncoder, evaluation: dict) -> None:
    with open(ARTIFACTS_DIR / "complexity_model.pkl", "wb") as f:
        pickle.dump(pipeline, f)

    with open(ARTIFACTS_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    with open(ARTIFACTS_DIR / "evaluation.json", "w") as f:
        json.dump(evaluation, f, indent=2)

    with open(ARTIFACTS_DIR / "feature_names.json", "w") as f:
        json.dump({"engineered_features": ENGINEERED_FEATURES}, f, indent=2)

    print(f"\nArtifacts saved to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    df = load_data()
    pipeline, label_encoder, evaluation = train_and_evaluate(df)
    save_artifacts(pipeline, label_encoder, evaluation)
    print("\nTraining complete.")
