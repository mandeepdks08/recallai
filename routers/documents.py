from fastapi import APIRouter, UploadFile
from services.ingestion import ingest_document

router = APIRouter(prefix="/document", tags=["document"])

@router.post("/add")
async def add_document(file: UploadFile):
    result = await ingest_document(file)
    return {"message": "Document ingested successfully", **result}