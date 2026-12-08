"""
SQLAlchemy ORM models for NeuroRoute.
All tables use UUID primary keys.
"""
import uuid
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import (
    String, Text, Float, Integer, Boolean,
    ForeignKey, DateTime, JSON, Enum as SAEnum
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database.base import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    conversations: Mapped[list["Conversation"]] = relationship(back_populates="user")
    documents: Mapped[list["Document"]] = relationship(back_populates="user")


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[Optional[str]] = mapped_column(String(36), ForeignKey("users.id"), nullable=True, index=True)
    title: Mapped[str] = mapped_column(String(500), default="New Conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    user: Mapped[Optional["User"]] = relationship(back_populates="conversations")
    inference_requests: Mapped[list["InferenceRequest"]] = relationship(back_populates="conversation")


class InferenceRequest(Base):
    __tablename__ = "inference_requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    conversation_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("conversations.id"), nullable=True, index=True
    )
    input_text: Mapped[str] = mapped_column(Text, nullable=False)
    complexity: Mapped[Optional[str]] = mapped_column(String(10))  # LOW/MEDIUM/HIGH
    selected_strategy: Mapped[Optional[str]] = mapped_column(String(50))
    selected_model: Mapped[Optional[str]] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending/running/success/error
    final_response: Mapped[Optional[str]] = mapped_column(Text)
    confidence_score: Mapped[Optional[float]] = mapped_column(Float)
    total_latency_ms: Mapped[Optional[int]] = mapped_column(Integer)
    total_tokens: Mapped[Optional[int]] = mapped_column(Integer)
    estimated_cost: Mapped[Optional[float]] = mapped_column(Float)
    actual_cost: Mapped[Optional[float]] = mapped_column(Float)
    escalation_count: Mapped[int] = mapped_column(Integer, default=0)
    requires_retrieval: Mapped[bool] = mapped_column(Boolean, default=False)
    requires_tools: Mapped[bool] = mapped_column(Boolean, default=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    conversation: Mapped[Optional["Conversation"]] = relationship(back_populates="inference_requests")
    execution_traces: Mapped[list["ExecutionTrace"]] = relationship(
        back_populates="inference_request", order_by="ExecutionTrace.sequence_number"
    )


class ExecutionTrace(Base):
    __tablename__ = "execution_traces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    inference_request_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("inference_requests.id"), nullable=False, index=True
    )
    node_name: Mapped[str] = mapped_column(String(100), nullable=False)
    node_status: Mapped[str] = mapped_column(String(20), default="pending")  # pending/running/success/error/skipped
    input_metadata: Mapped[Optional[dict]] = mapped_column(JSON)
    output_metadata: Mapped[Optional[dict]] = mapped_column(JSON)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer)
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    sequence_number: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    inference_request: Mapped["InferenceRequest"] = relationship(back_populates="execution_traces")


class ModelProvider(Base):
    __tablename__ = "model_providers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    provider_name: Mapped[str] = mapped_column(String(50), nullable=False)  # gemini, ollama
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_type: Mapped[str] = mapped_column(String(30), default="llm")  # llm/embedding/multimodal
    capabilities: Mapped[Optional[dict]] = mapped_column(JSON)  # {"reasoning": true, "code": true, ...}
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    configuration: Mapped[Optional[dict]] = mapped_column(JSON)
    avg_latency_ms: Mapped[Optional[float]] = mapped_column(Float)
    total_requests: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_cost: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[Optional[str]] = mapped_column(String(36), ForeignKey("users.id"), nullable=True, index=True)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    file_type: Mapped[str] = mapped_column(String(10))  # pdf/txt/docx/md
    processing_status: Mapped[str] = mapped_column(String(20), default="pending")
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    file_size_bytes: Mapped[Optional[int]] = mapped_column(Integer)
    storage_path: Mapped[Optional[str]] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    user: Mapped[Optional["User"]] = relationship(back_populates="documents")


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    benchmark_name: Mapped[str] = mapped_column(String(200))
    execution_mode: Mapped[str] = mapped_column(String(20))  # fixed/adaptive
    dataset_name: Mapped[str] = mapped_column(String(100))
    total_requests: Mapped[int] = mapped_column(Integer, default=0)
    successful_requests: Mapped[int] = mapped_column(Integer, default=0)
    average_latency_ms: Mapped[Optional[float]] = mapped_column(Float)
    p95_latency_ms: Mapped[Optional[float]] = mapped_column(Float)
    average_cost: Mapped[Optional[float]] = mapped_column(Float)
    total_tokens: Mapped[Optional[int]] = mapped_column(Integer)
    average_confidence: Mapped[Optional[float]] = mapped_column(Float)
    quality_score: Mapped[Optional[float]] = mapped_column(Float)
    escalation_rate: Mapped[Optional[float]] = mapped_column(Float)
    failure_rate: Mapped[Optional[float]] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    results: Mapped[list["BenchmarkResult"]] = relationship(back_populates="benchmark_run")


class BenchmarkResult(Base):
    __tablename__ = "benchmark_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    benchmark_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("benchmark_runs.id"), nullable=False, index=True
    )
    inference_request_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("inference_requests.id"), nullable=True
    )
    input_text: Mapped[str] = mapped_column(Text)
    expected_output: Mapped[Optional[str]] = mapped_column(Text)
    actual_output: Mapped[Optional[str]] = mapped_column(Text)
    success: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer)
    cost: Mapped[Optional[float]] = mapped_column(Float)
    tokens_used: Mapped[Optional[int]] = mapped_column(Integer)
    quality_score: Mapped[Optional[float]] = mapped_column(Float)
    complexity: Mapped[Optional[str]] = mapped_column(String(10))
    strategy_used: Mapped[Optional[str]] = mapped_column(String(50))

    benchmark_run: Mapped["BenchmarkRun"] = relationship(back_populates="results")


class SystemSetting(Base):
    __tablename__ = "system_settings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    setting_key: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    setting_value: Mapped[Optional[str]] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
