from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.database.db import get_db
from backend.models.schemas import IngestURLRequest
from backend.services.ingestion_service import ingest_webpage


router = APIRouter()


@router.post("/ingest/url")
def ingest_webpage_endpoint(
    request: IngestURLRequest,
    db: Session = Depends(get_db),
):
    return ingest_webpage(db, request)
