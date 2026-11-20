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

async def conversations_list() -> list[dict[str, Any]]:
    es_response = await es_client.fetch_first_and_last_turn_for_each_conversation_id()
    buckets = es_response["aggregations"]["conversations"]["buckets"]
    conversations = []
    for bucket in buckets:
        first_turn = bucket["first_turn"]["hits"]["hits"][0]["_source"]
        last_turn = bucket["last_turn"]["hits"]["hits"][0]["_source"]
        if first_turn["turn_number"] != 1:
            continue
        conversations.append({
            "conversation_id": bucket["key"],
            "first_query": first_turn["user_query"],
            "last_turn_timestamp": last_turn["created_at"],
        })
    return conversations
