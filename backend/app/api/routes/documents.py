"""Document upload and management endpoints."""
import uuid
import shutil
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc

from app.database.base import get_db
from app.models.db_models import Document
from app.schemas.documents import DocumentResponse, DocumentSearchRequest, DocumentSearchResponse
from app.ai.rag.ingestion import ingest_document
from app.ai.rag.vector_store import get_vector_store
from app.core.config import get_settings
from app.core.security import get_current_user
from app.core.exceptions import DocumentNotFoundError
from app.core.logging import get_logger

router = APIRouter(prefix="/api/documents", tags=["documents"])
logger = get_logger(__name__)
settings = get_settings()

ALLOWED_TYPES = {"pdf", "txt", "docx", "md"}
MAX_FILE_SIZE_MB = 50


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # Validate file type
    filename = file.filename or "upload"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"File type '{ext}' not supported. Allowed: {', '.join(ALLOWED_TYPES)}",
        )

    # Read and validate size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_FILE_SIZE_MB} MB)")

    # Save to upload directory
    document_id = str(uuid.uuid4())
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    storage_path = upload_dir / f"{document_id}.{ext}"
    with open(storage_path, "wb") as f:
        f.write(content)

    # Create DB record
    doc = Document(
        id=document_id,
        user_id=current_user.get("user_id"),
        filename=filename,
        file_type=ext,
        processing_status="processing",
        file_size_bytes=len(content),
        storage_path=str(storage_path),
    )
    db.add(doc)
    await db.commit()

    # Ingest (run inline — fast enough for typical docs)
    try:
        chunk_count = await ingest_document(storage_path, document_id, filename, ext)
        doc.processing_status = "ready"
        doc.chunk_count = chunk_count
    except Exception as e:
        logger.error("Document ingestion failed", document_id=document_id, error=str(e))
        doc.processing_status = "error"
        doc.chunk_count = 0

    await db.commit()
    await db.refresh(doc)
    return DocumentResponse.model_validate(doc)


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    result = await db.execute(
        select(Document).order_by(desc(Document.created_at))
    )
    return [DocumentResponse.model_validate(d) for d in result.scalars().all()]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    doc = await db.get(Document, document_id)
    if not doc:
        raise DocumentNotFoundError(document_id)
    return DocumentResponse.model_validate(doc)


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    doc = await db.get(Document, document_id)
    if not doc:
        raise DocumentNotFoundError(document_id)

    # Remove from vector store
    vector_store = get_vector_store()
    removed = await vector_store.delete_document(document_id)

    # Delete file
    if doc.storage_path:
        try:
            Path(doc.storage_path).unlink(missing_ok=True)
        except Exception:
            pass

    await db.delete(doc)
    await db.commit()
    return {"status": "success", "data": {"document_id": document_id, "chunks_removed": removed}}


@router.post("/search", response_model=DocumentSearchResponse)
async def search_documents(
    request: DocumentSearchRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    vector_store = get_vector_store()
    chunks = await vector_store.search(
        query=request.query,
        document_ids=request.document_ids,
        top_k=request.top_k,
    )
    from app.schemas.documents import DocumentChunk
    return DocumentSearchResponse(
        query=request.query,
        chunks=[
            DocumentChunk(
                document_id=c["document_id"],
                filename=c["source"],
                chunk_text=c["text"],
                relevance_score=c["relevance_score"],
                chunk_index=c["chunk_index"],
            )
            for c in chunks
        ],
        total_found=len(chunks),
    )
