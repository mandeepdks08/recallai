from typing import Any

from fastapi import HTTPException

from services.elasticsearch_client import es_client


async def fetch_conversation_history_or_raise(conversation_id: str) -> list[dict[str, Any]]:
    es_response = await es_client.fetch_conversation_history(conversation_id)
    hits = es_response["hits"]["hits"]
    conversation_history = [hit["_source"] for hit in hits]
    if not conversation_history:
        raise HTTPException(
            status_code=400,
            detail=f"No conversation exists with the given the conversation id: {conversation_id}"
        )
    conversation_history.sort(key=lambda turn: turn["turn_number"])
    return conversation_history
