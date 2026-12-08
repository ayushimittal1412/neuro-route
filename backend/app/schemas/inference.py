"""Pydantic schemas for inference requests and responses."""
from typing import Optional
from datetime import datetime
from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    input_text: str = Field(..., min_length=1, max_length=50000)
    conversation_id: Optional[str] = None
    document_ids: Optional[list[str]] = None  # specific docs to search
    max_cost: Optional[float] = None
    max_tokens: Optional[int] = None
    force_strategy: Optional[str] = None  # override routing (for testing)


class ComplexityEstimate(BaseModel):
    complexity: str  # LOW / MEDIUM / HIGH
    probabilities: dict[str, float]
    estimated_tokens: int
    requires_retrieval: bool
    requires_tools: bool
    requires_verification: bool
    reasoning: list[str]


class ExecutionTraceNode(BaseModel):
    node_name: str
    node_status: str
    duration_ms: Optional[int]
    input_metadata: Optional[dict] = None
    output_metadata: Optional[dict] = None
    error_message: Optional[str] = None
    sequence_number: int


class InferenceResponse(BaseModel):
    request_id: str
    status: str
    final_response: Optional[str] = None
    complexity: Optional[str] = None
    selected_strategy: Optional[str] = None
    selected_model: Optional[str] = None
    confidence_score: Optional[float] = None
    requires_retrieval: bool = False
    requires_tools: bool = False
    escalation_count: int = 0
    total_tokens: Optional[int] = None
    estimated_cost: Optional[float] = None
    actual_cost: Optional[float] = None
    total_latency_ms: Optional[int] = None
    execution_trace: list[ExecutionTraceNode] = []
    created_at: datetime
    error_message: Optional[str] = None

    class Config:
        from_attributes = True


class InferenceHistoryItem(BaseModel):
    id: str
    input_text: str
    complexity: Optional[str]
    selected_strategy: Optional[str]
    selected_model: Optional[str]
    status: str
    confidence_score: Optional[float]
    total_latency_ms: Optional[int]
    estimated_cost: Optional[float]
    created_at: datetime

    class Config:
        from_attributes = True


class RoutingEstimateRequest(BaseModel):
    input_text: str = Field(..., min_length=1, max_length=50000)
    max_cost: Optional[float] = None
