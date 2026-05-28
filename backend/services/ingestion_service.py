import uuid

from fastapi import HTTPException
from sqlalchemy.orm import Session

from backend.database import crud
from backend.models.schemas import IngestURLRequest
from backend.utils.logging import get_logger
from src.pipeline import ingest_url
from src.rag_pipeline import refresh_retriever
from src.workspace_manager import WorkspaceManager


logger = get_logger(__name__)


def ingest_webpage(db: Session, request: IngestURLRequest) -> dict:
    source_url = request.url
    workspace = (
        request.workspace_id
        or request.workspace_name
        or WorkspaceManager.get_workspace()
        or f"session_{uuid.uuid4().hex[:8]}"
    )

    logger.info(
        "Ingestion request received",
        extra={
            "event": "ingestion_request",
            "context": {
                "workspace_name": workspace,
                "source_url": source_url,
            },
        },
    )

    WorkspaceManager.set_workspace(workspace)
    logger.info(
        "Workspace activated",
        extra={
            "event": "workspace_operation",
            "context": {
                "workspace_name": workspace,
                "operation": "set_workspace",
            },
        },
    )

    try:
        result = ingest_url(source_url)
        refresh_retriever(workspace_name=workspace)

        source = crud.create_source(
            db,
            workspace_name=workspace,
            source_type="webpage",
            source_name=result.get("title", "Unknown"),
            source_url=source_url,
            status="indexed",
        )
        crud.record_ingestion_history(
            db,
            workspace_name=workspace,
            source_id=source.id,
            source_type="webpage",
            source_name=source.source_name,
            source_url=source.source_url,
            status="success",
            message="URL indexed successfully",
        )
        logger.info(
            "Ingestion completed",
            extra={
                "event": "ingestion_request",
                "context": {
                    "workspace_name": workspace,
                    "source_id": source.id,
                    "source_url": source_url,
                    "status": "success",
                    "total_chunks_created": result.get("chunks", 0),
                    "vector_insertion": result.get("vector_insertion", {}),
                    "vector_total_documents": result.get("vector_state", {}).get("total_documents"),
                    "chunk_previews": result.get("chunk_diagnostics", [])[:5],
                },
            },
        )

        return {
            "status": "success",
            "workspace": workspace,
            "title": result.get("title", "Unknown"),
            "url": source_url,
            "chunks": result.get("chunks", 0),
            "vector_insertion": result.get("vector_insertion", {}),
            "vector_total_documents": result.get("vector_state", {}).get("total_documents"),
            "source_id": source.id,
        }
    except Exception as exc:
        crud.record_ingestion_history(
            db,
            workspace_name=workspace,
            source_type="webpage",
            source_url=source_url,
            status="failed",
            message=str(exc),
        )
        logger.exception(
            "Ingestion failed",
            extra={
                "event": "api_failure",
                "context": {
                    "workspace_name": workspace,
                    "source_url": source_url,
                    "status": "failed",
                },
            },
        )
        raise HTTPException(
            status_code=502,
            detail=f"URL ingestion failed: {str(exc)}",
        ) from exc
