"""Inference API endpoints."""
import json
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, desc

from app.database.base import get_db
from app.models.db_models import InferenceRequest as DBInferenceRequest, ExecutionTrace, Conversation
from app.schemas.inference import (
    InferenceRequest, InferenceResponse, InferenceHistoryItem,
    RoutingEstimateRequest, ExecutionTraceNode
)
from app.ai.orchestration.pipeline import run_inference
from app.ai.complexity.estimator import get_estimator
from app.ai.routing.router import get_router
from app.core.security import get_current_user
from app.core.logging import get_logger
import uuid
from datetime import datetime, timezone

router = APIRouter(prefix="/api/inference", tags=["inference"])
logger = get_logger(__name__)


@router.post("", response_model=InferenceResponse)
async def create_inference(
    request: InferenceRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    request_id = str(uuid.uuid4())

    # Create DB record (pending)
    db_request = DBInferenceRequest(
        id=request_id,
        conversation_id=request.conversation_id,
        input_text=request.input_text,
        status="running",
    )
    db.add(db_request)
    await db.commit()

    # Run pipeline
    result = await run_inference(
        input_text=request.input_text,
        request_id=request_id,
        conversation_id=request.conversation_id,
        document_ids=request.document_ids,
        max_cost=request.max_cost,
        max_tokens=request.max_tokens,
        force_strategy=request.force_strategy,
    )

    # Persist trace nodes
    for trace in result.get("execution_trace", []):
        db.add(ExecutionTrace(
            id=str(uuid.uuid4()),
            inference_request_id=request_id,
            node_name=trace.get("node_name", ""),
            node_status=trace.get("node_status", ""),
            input_metadata=trace.get("input_metadata"),
            output_metadata=trace.get("output_metadata"),
            duration_ms=trace.get("duration_ms"),
            error_message=trace.get("error_message"),
            sequence_number=trace.get("sequence_number", 0),
        ))

    # Update DB record with results
    db_request.status = result.get("status", "error")
    db_request.complexity = result.get("complexity")
    db_request.selected_strategy = result.get("strategy")
    db_request.selected_model = result.get("model_name_used")
    db_request.final_response = result.get("final_response", "")
    db_request.confidence_score = result.get("confidence_score")
    db_request.total_latency_ms = result.get("total_latency_ms")
    db_request.total_tokens = result.get("total_tokens")
    db_request.estimated_cost = result.get("total_cost")
    db_request.escalation_count = result.get("escalation_count", 0)
    db_request.requires_retrieval = result.get("requires_retrieval", False)
    db_request.requires_tools = result.get("requires_tools", False)
    db_request.error_message = result.get("error_message")

    await db.commit()
    await db.refresh(db_request)

    # Update conversation timestamp
    if request.conversation_id:
        conv = await db.get(Conversation, request.conversation_id)
        if conv:
            conv.updated_at = datetime.now(timezone.utc)
            await db.commit()

    trace_nodes = [
        ExecutionTraceNode(**t)
        for t in result.get("execution_trace", [])
    ]

    return InferenceResponse(
        request_id=request_id,
        status=result.get("status", "error"),
        final_response=result.get("final_response"),
        complexity=result.get("complexity"),
        selected_strategy=result.get("strategy"),
        selected_model=result.get("model_name_used"),
        confidence_score=result.get("confidence_score"),
        requires_retrieval=result.get("requires_retrieval", False),
        requires_tools=result.get("requires_tools", False),
        escalation_count=result.get("escalation_count", 0),
        total_tokens=result.get("total_tokens"),
        estimated_cost=result.get("total_cost"),
        total_latency_ms=result.get("total_latency_ms"),
        execution_trace=trace_nodes,
        created_at=db_request.created_at,
        error_message=result.get("error_message"),
    )


@router.post("/stream")
async def stream_inference(
    request: InferenceRequest,
    current_user: dict = Depends(get_current_user),
):
    """SSE streaming endpoint. Streams execution events then the final response."""
    async def event_generator():
        request_id = str(uuid.uuid4())
        yield f"data: {json.dumps({'event': 'start', 'request_id': request_id})}\n\n"

        try:
            result = await run_inference(
                input_text=request.input_text,
                request_id=request_id,
                conversation_id=request.conversation_id,
                document_ids=request.document_ids,
                max_cost=request.max_cost,
                force_strategy=request.force_strategy,
            )

            # Stream trace events
            for trace in result.get("execution_trace", []):
                yield f"data: {json.dumps({'event': 'trace', 'node': trace})}\n\n"

            # Stream final result
            yield f"data: {json.dumps({'event': 'complete', 'result': {k: v for k, v in result.items() if k not in ('execution_trace',) and isinstance(v, (str, int, float, bool, type(None)))}})}\n\n"
            yield f"data: {json.dumps({'event': 'done'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'event': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history", response_model=list[InferenceHistoryItem])
async def get_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    offset = (page - 1) * page_size
    result = await db.execute(
        select(DBInferenceRequest)
        .order_by(desc(DBInferenceRequest.created_at))
        .offset(offset)
        .limit(page_size)
    )
    requests = result.scalars().all()
    return [InferenceHistoryItem.model_validate(r) for r in requests]


@router.get("/{request_id}", response_model=InferenceResponse)
async def get_inference(
    request_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    db_request = await db.get(DBInferenceRequest, request_id)
    if not db_request:
        raise HTTPException(status_code=404, detail="Request not found")

    trace_result = await db.execute(
        select(ExecutionTrace)
        .where(ExecutionTrace.inference_request_id == request_id)
        .order_by(ExecutionTrace.sequence_number)
    )
    traces = trace_result.scalars().all()

    trace_nodes = [
        ExecutionTraceNode(
            node_name=t.node_name,
            node_status=t.node_status,
            duration_ms=t.duration_ms,
            input_metadata=t.input_metadata,
            output_metadata=t.output_metadata,
            error_message=t.error_message,
            sequence_number=t.sequence_number,
        )
        for t in traces
    ]

    return InferenceResponse(
        request_id=db_request.id,
        status=db_request.status,
        final_response=db_request.final_response,
        complexity=db_request.complexity,
        selected_strategy=db_request.selected_strategy,
        selected_model=db_request.selected_model,
        confidence_score=db_request.confidence_score,
        requires_retrieval=db_request.requires_retrieval,
        requires_tools=db_request.requires_tools,
        escalation_count=db_request.escalation_count,
        total_tokens=db_request.total_tokens,
        estimated_cost=db_request.estimated_cost,
        total_latency_ms=db_request.total_latency_ms,
        execution_trace=trace_nodes,
        created_at=db_request.created_at,
        error_message=db_request.error_message,
    )


@router.get("/{request_id}/trace")
async def get_trace(
    request_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    result = await db.execute(
        select(ExecutionTrace)
        .where(ExecutionTrace.inference_request_id == request_id)
        .order_by(ExecutionTrace.sequence_number)
    )
    traces = result.scalars().all()
    return {
        "status": "success",
        "data": [
            {
                "node_name": t.node_name,
                "node_status": t.node_status,
                "duration_ms": t.duration_ms,
                "input_metadata": t.input_metadata,
                "output_metadata": t.output_metadata,
                "error_message": t.error_message,
                "sequence_number": t.sequence_number,
            }
            for t in traces
        ],
    }


@router.post("/routing/estimate")
async def estimate_routing(
    request: RoutingEstimateRequest,
    current_user: dict = Depends(get_current_user),
):
    estimator = get_estimator()
    estimate = estimator.estimate(request.input_text)
    router = get_router()
    from app.ai.complexity.estimator import ComplexityEstimate
    decision = router.route(estimate, max_cost=request.max_cost)
    return {
        "status": "success",
        "data": {
            "complexity": estimate.complexity,
            "probabilities": estimate.probabilities,
            "estimated_tokens": estimate.estimated_tokens,
            "requires_retrieval": estimate.requires_retrieval,
            "requires_tools": estimate.requires_tools,
            "requires_verification": estimate.requires_verification,
            "reasoning": estimate.reasoning,
            "strategy": decision.strategy,
            "primary_provider": decision.primary_provider,
            "routing_rationale": decision.rationale,
        },
    }
