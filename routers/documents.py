from fastapi import APIRouter, UploadFile

router = APIRouter(prefix="/documents", tags=["documents"])

@router.post("/add")
async def add_document(file: UploadFile):
    pass