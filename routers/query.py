from collections.abc import AsyncIterator

from fastapi import APIRouter
from starlette.responses import StreamingResponse

from services.answer_query import answer_query as answer
from rest_models.query import QueryRequest

router = APIRouter(prefix="", tags=["query"])

@router.post("/query")
async def answer_query(request: QueryRequest):
    return StreamingResponse(
        answer(request),
        media_type="text/event-stream"
    )