"""
Generate a labeled complexity dataset for the NeuroRoute classifier.

Combines:
- Carefully crafted synthetic examples (documented below)
- Deterministic feature labeling rules used only for initial labeling guidance,
  NOT as a replacement for the ML model itself.

Dataset fields:
  query, query_length, word_count, sentence_count, task_type,
  requires_retrieval, requires_tools, requires_reasoning, complexity_label

Run:
  python ml/scripts/generate_dataset.py
"""
import json
import random
import csv
import os
from pathlib import Path

random.seed(42)  # Reproducibility

DATASET_DIR = Path(__file__).parent.parent / "datasets"
DATASET_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Synthetic labeled examples
# Each entry: (query, task_type, requires_retrieval, requires_tools, requires_reasoning, label)
# ---------------------------------------------------------------------------
LOW_EXAMPLES = [
    ("What is machine learning?", "definition", False, False, False, "LOW"),
    ("Define neural network.", "definition", False, False, False, "LOW"),
    ("What is the capital of France?", "factual", False, False, False, "LOW"),
    ("What does API stand for?", "definition", False, False, False, "LOW"),
    ("What is 15 plus 27?", "arithmetic", False, True, False, "LOW"),
    ("Translate hello to Spanish.", "translation", False, False, False, "LOW"),
    ("What is supervised learning?", "definition", False, False, False, "LOW"),
    ("What is a Python list?", "definition", False, False, False, "LOW"),
    ("What year was Python created?", "factual", False, False, False, "LOW"),
    ("What is RAM?", "definition", False, False, False, "LOW"),
    ("Summarize this sentence: AI is transforming industries.", "summarization", False, False, False, "LOW"),
    ("What is 100 divided by 4?", "arithmetic", False, True, False, "LOW"),
    ("What does HTTP stand for?", "definition", False, False, False, "LOW"),
    ("What is the Pythagorean theorem?", "definition", False, False, False, "LOW"),
    ("What is a function in programming?", "definition", False, False, False, "LOW"),
    ("List three primary colors.", "factual", False, False, False, "LOW"),
    ("What is entropy in information theory?", "definition", False, False, False, "LOW"),
    ("What is the speed of light?", "factual", False, False, False, "LOW"),
    ("What is a database?", "definition", False, False, False, "LOW"),
    ("What is natural language processing?", "definition", False, False, False, "LOW"),
    ("Calculate 7 times 8.", "arithmetic", False, True, False, "LOW"),
    ("What is Docker?", "definition", False, False, False, "LOW"),
    ("What is a REST API?", "definition", False, False, False, "LOW"),
    ("What is gradient descent?", "definition", False, False, False, "LOW"),
    ("What is a tensor?", "definition", False, False, False, "LOW"),
    ("What is JSON?", "definition", False, False, False, "LOW"),
    ("What does CPU stand for?", "definition", False, False, False, "LOW"),
    ("What is recursion in programming?", "definition", False, False, False, "LOW"),
    ("What is the difference between AI and ML?", "comparison", False, False, True, "LOW"),
    ("What is an algorithm?", "definition", False, False, False, "LOW"),
]

MEDIUM_EXAMPLES = [
    ("Explain how gradient descent works step by step.", "explanation", False, False, True, "MEDIUM"),
    ("Compare SQL and NoSQL databases and when to use each.", "comparison", False, False, True, "MEDIUM"),
    ("Summarize the key findings in my uploaded research paper.", "document_qa", True, False, False, "MEDIUM"),
    ("What are the trade-offs between microservices and monolithic architecture?", "analysis", False, False, True, "MEDIUM"),
    ("Explain the bias-variance trade-off in machine learning.", "explanation", False, False, True, "MEDIUM"),
    ("How does attention mechanism work in transformers?", "explanation", False, False, True, "MEDIUM"),
    ("What are the main causes of overfitting and how to prevent them?", "explanation", False, False, True, "MEDIUM"),
    ("Explain how HTTPS works from client to server.", "explanation", False, False, True, "MEDIUM"),
    ("Compare Python and JavaScript for backend development.", "comparison", False, False, True, "MEDIUM"),
    ("Analyze the uploaded sales CSV and describe the top-selling product.", "data_analysis", True, True, True, "MEDIUM"),
    ("What are the differences between supervised, unsupervised, and reinforcement learning?", "comparison", False, False, True, "MEDIUM"),
    ("Explain the CAP theorem and its implications.", "explanation", False, False, True, "MEDIUM"),
    ("How does a convolutional neural network process images?", "explanation", False, False, True, "MEDIUM"),
    ("What is BERT and how does it differ from GPT?", "comparison", False, False, True, "MEDIUM"),
    ("Describe the MapReduce programming model.", "explanation", False, False, True, "MEDIUM"),
    ("What is the difference between process and thread in operating systems?", "comparison", False, False, True, "MEDIUM"),
    ("Explain the SOLID principles in software design.", "explanation", False, False, True, "MEDIUM"),
    ("What are the main differences between TCP and UDP?", "comparison", False, False, True, "MEDIUM"),
    ("How do you implement a binary search tree?", "explanation", False, False, True, "MEDIUM"),
    ("Explain what a Python decorator is with examples.", "explanation", False, True, True, "MEDIUM"),
    ("What are the key differences between REST and GraphQL?", "comparison", False, False, True, "MEDIUM"),
    ("Explain how database indexing improves query performance.", "explanation", False, False, True, "MEDIUM"),
    ("What are design patterns in software engineering? Give examples.", "explanation", False, False, True, "MEDIUM"),
    ("How does garbage collection work in Java?", "explanation", False, False, True, "MEDIUM"),
    ("Explain the concept of eventual consistency in distributed systems.", "explanation", False, False, True, "MEDIUM"),
    ("Compare batch processing and stream processing.", "comparison", False, False, True, "MEDIUM"),
    ("What are the main challenges in natural language understanding?", "analysis", False, False, True, "MEDIUM"),
    ("Explain how OAuth 2.0 authorization flow works.", "explanation", False, False, True, "MEDIUM"),
    ("What is the difference between precision and recall in ML?", "explanation", False, False, True, "MEDIUM"),
    ("How do vector databases work and when should you use them?", "explanation", False, False, True, "MEDIUM"),
]

HIGH_EXAMPLES = [
    ("Compare microservices and monolithic architectures and explain the trade-offs for a high-traffic financial platform.", "analysis", False, False, True, "HIGH"),
    ("Analyze the attached quarterly revenue CSV, identify seasonal trends, calculate YoY growth rates, and predict next quarter.", "data_analysis", True, True, True, "HIGH"),
    ("Debug this Python code: def fib(n):\n    if n <= 1: return n\n    return fib(n-1) + fib(n-2)\nWhy is it slow for n=40 and how would you optimize it?", "debugging", False, True, True, "HIGH"),
    ("Design a scalable real-time recommendation system for an e-commerce platform with 10 million daily active users.", "design", False, False, True, "HIGH"),
    ("Explain the mathematical foundations of backpropagation including the chain rule application, gradient flow, and vanishing gradient problem.", "explanation", False, False, True, "HIGH"),
    ("Compare all major cloud providers (AWS, GCP, Azure) for running a machine learning pipeline at scale, including cost estimates.", "comparison", False, True, True, "HIGH"),
    ("Given the uploaded research papers, synthesize the key methodological differences between BERT, GPT-3, and T5 architectures.", "synthesis", True, False, True, "HIGH"),
    ("Implement a multi-threaded web scraper in Python with rate limiting, error handling, and automatic retry logic.", "coding", False, True, True, "HIGH"),
    ("Analyze this Python code for performance bottlenecks and security vulnerabilities, then provide an optimized version.", "code_analysis", False, True, True, "HIGH"),
    ("Design a database schema for a multi-tenant SaaS application supporting 1000 organizations with row-level security.", "design", False, False, True, "HIGH"),
    ("Explain how to implement a distributed transaction system using the Saga pattern, with failure recovery mechanisms.", "explanation", False, False, True, "HIGH"),
    ("Compare the performance characteristics of different sorting algorithms and derive their complexity proofs.", "analysis", False, True, True, "HIGH"),
    ("Given the uploaded financial report, calculate key financial ratios, identify risks, and provide investment recommendations.", "financial_analysis", True, True, True, "HIGH"),
    ("Design a fault-tolerant message queue system that guarantees exactly-once delivery at scale.", "design", False, False, True, "HIGH"),
    ("Explain the theoretical foundations of reinforcement learning including Bellman equations, Q-learning, and policy gradients.", "explanation", False, False, True, "HIGH"),
    ("Analyze multiple uploaded documents and identify contradictions, common themes, and knowledge gaps.", "synthesis", True, False, True, "HIGH"),
    ("Build a complete CI/CD pipeline design for a microservices application with automated testing, security scanning, and canary deployments.", "design", False, False, True, "HIGH"),
    ("Implement and explain a custom neural network from scratch using only NumPy, including forward pass, backpropagation, and training loop.", "coding", False, True, True, "HIGH"),
    ("Given a dataset with 50 features, describe a complete feature selection, model selection, and hyperparameter tuning strategy.", "analysis", True, True, True, "HIGH"),
    ("Analyze the trade-offs between consistency models (strong, causal, eventual) for a globally distributed database system.", "analysis", False, False, True, "HIGH"),
    ("Compare transformer architectures across domains: NLP, computer vision, and reinforcement learning, with mathematical justification.", "analysis", False, False, True, "HIGH"),
    ("Design a comprehensive monitoring and observability stack for a production Kubernetes cluster.", "design", False, False, True, "HIGH"),
    ("Explain zero-knowledge proofs and implement a simple example in Python.", "explanation", False, True, True, "HIGH"),
    ("Analyze the uploaded codebase for architectural patterns, anti-patterns, and provide a refactoring plan.", "code_analysis", True, True, True, "HIGH"),
    ("Given conflicting information across multiple documents, determine the most evidence-supported conclusion about climate impact.", "synthesis", True, False, True, "HIGH"),
    ("Design and implement a rate limiter that handles 1 million requests per second using Redis.", "design", False, True, True, "HIGH"),
    ("Prove why RSA encryption is secure and explain how a timing side-channel attack could compromise it.", "analysis", False, False, True, "HIGH"),
    ("Analyze historical stock data from the uploaded CSV, apply multiple technical indicators, and produce a trading signal.", "financial_analysis", True, True, True, "HIGH"),
    ("Compare all Python async frameworks (asyncio, Trio, AnyIO) with benchmarks and use-case recommendations.", "comparison", False, True, True, "HIGH"),
    ("Explain and implement the RAFT consensus algorithm, handling leader election and log replication edge cases.", "coding", False, True, True, "HIGH"),
]


def compute_features(query: str) -> dict:
    """Compute query-level features used both in the dataset and by the classifier."""
    words = query.split()
    sentences = [s.strip() for s in query.replace("?", ".").replace("!", ".").split(".") if s.strip()]

    import re
    has_math = bool(re.search(r'[\+\-\*\/\=\^]|\d+\s*[\+\-\*\/]\s*\d+|calculate|compute|equation|formula', query, re.I))
    has_code = bool(re.search(r'def |class |import |function|{|}|\(\)|code|debug|implement|script', query, re.I))
    technical_terms = ["algorithm", "neural", "database", "distributed", "architecture", "api", "protocol",
                       "compiler", "async", "cache", "latency", "throughput", "ml", "ai", "gradient",
                       "tensor", "vector", "matrix", "schema", "query", "thread", "process", "kubernetes"]
    tech_count = sum(1 for t in technical_terms if t.lower() in query.lower())

    return {
        "query_length": len(query),
        "word_count": len(words),
        "sentence_count": max(1, len(sentences)),
        "has_math": int(has_math),
        "has_code": int(has_code),
        "technical_density": round(tech_count / max(len(words), 1), 4),
        "avg_word_length": round(sum(len(w) for w in words) / max(len(words), 1), 2),
        "question_count": query.count("?"),
    }


def build_dataset() -> list[dict]:
    rows = []
    all_examples = LOW_EXAMPLES + MEDIUM_EXAMPLES + HIGH_EXAMPLES
    for query, task_type, req_retrieval, req_tools, req_reasoning, label in all_examples:
        features = compute_features(query)
        rows.append({
            "query": query,
            "task_type": task_type,
            "requires_retrieval": req_retrieval,
            "requires_tools": req_tools,
            "requires_reasoning": req_reasoning,
            "complexity_label": label,
            **features,
        })
    return rows


def save_dataset(rows: list[dict]) -> None:
    # Save CSV
    csv_path = DATASET_DIR / "complexity_dataset.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Save JSON (for inspection)
    json_path = DATASET_DIR / "complexity_dataset.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print(f"Dataset saved: {len(rows)} examples")
    low_count = sum(1 for r in rows if r["complexity_label"] == "LOW")
    med_count = sum(1 for r in rows if r["complexity_label"] == "MEDIUM")
    high_count = sum(1 for r in rows if r["complexity_label"] == "HIGH")
    print(f"  LOW: {low_count}, MEDIUM: {med_count}, HIGH: {high_count}")


if __name__ == "__main__":
    rows = build_dataset()
    save_dataset(rows)
    print(f"\nDataset written to {DATASET_DIR}")
    print("\nLimitations of this dataset:")
    print("  - Entirely synthetic; real-world distribution may differ.")
    print("  - Labels reflect author judgment; edge cases are subjective.")
    print("  - 90 examples is small; expand before production use.")
