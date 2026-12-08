"""Pydantic schemas for document management."""
from typing import Optional
from datetime import datetime
from pydantic import BaseModel


class DocumentResponse(BaseModel):
    id: str
    filename: str
    file_type: str
    processing_status: str
    chunk_count: int
    file_size_bytes: Optional[int]
    created_at: datetime

    class Config:
        from_attributes = True


class DocumentSearchRequest(BaseModel):
    query: str
    document_ids: Optional[list[str]] = None
    top_k: int = 5


class DocumentChunk(BaseModel):
    document_id: str
    filename: str
    chunk_text: str
    relevance_score: float
    chunk_index: int


class DocumentSearchResponse(BaseModel):
    query: str
    chunks: list[DocumentChunk]
    total_found: int
