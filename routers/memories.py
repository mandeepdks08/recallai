from typing import Optional

from elasticsearch import NotFoundError
from fastapi import APIRouter, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

from services.memory import delete_memories, list_memories, update_user_memory

router = APIRouter(prefix="/memories", tags=["memories"])


class MemoryUpdateRequest(BaseModel):
    memory: str = Field(min_length=1)


@router.get("/list")
async def list_memories_route() -> dict[str, list[dict[str, str]]]:
    return await list_memories()


@router.patch("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def update_memory_route(memory_id: str, request: MemoryUpdateRequest) -> Response:
    try:
        await update_user_memory(memory_id, request.memory)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail="Memory not found") from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memories_route(memory_id: Optional[str] = Query(default=None, min_length=1)) -> Response:
    await delete_memories(memory_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
