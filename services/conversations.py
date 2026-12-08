import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import HTTPException

from data_classes.conversation_summary import ConversationSummary
from data_classes.conversation_turn import ConversationTurn
from data_classes.llm_usage import LLMUsage
from prompts import SYSTEM_PROMPT, CONVERSATION_SUMMARY_PROMPT
from services.elasticsearch_client import es_client
from services.llm_client import llm_client

CONVERSATION_SUMMARY_UPDATE_PROMPT = f"{SYSTEM_PROMPT}\n{CONVERSATION_SUMMARY_PROMPT}"
CONVERSATION_SUMMARY_MODEL = "gpt-6-luna"
CONVERSATION_SUMMARY_INDEX = "recallai-conversation-summaries"
CONVERSATION_TURNS_INDEX = "recallai-turns"
MEMORIES_INDEX = "recallai-memories"
DELETE_BATCH_SIZE = 1000

logger = logging.getLogger(__name__)

def _to_datetime_object(date_time: str) -> datetime:
    return datetime.fromisoformat(
        date_time.replace("Z", "+00:00")
    )

def _create_conversation_summary_input(
        conversation_history: list[ConversationTurn],
        existing_summary: str
) -> list[dict[str, Any]]:
    history = conversation_history[-5:] if len(conversation_history) > 5 else conversation_history
    messages = []
    for item in history:
        messages.append({
            "role": "user",
            "content": item.user_query
        })
        messages.append({
            "role": "assistant",
            "content": item.agent_response
        })
    messages.append({
        "role": "user",
        "content": f"Generate the updated summary. Existing summary - \n{existing_summary}"
    })
    return messages

async def store_conversation_turn(
        turn_id: str,
        conversation_id: str,
        turn_number: int,
        user_query: str,
        agent_response: str,
        model: str,
        llm_usage: LLMUsage
) -> ConversationTurn:
    conversation_turn = ConversationTurn(
        turn_id=turn_id,
        turn_number=turn_number,
        conversation_id=conversation_id,
        user_query=user_query,
        agent_response=agent_response,
        created_at=datetime.now(timezone.utc),
        model=model,
        input_tokens=llm_usage.input_tokens,
        output_tokens=llm_usage.output_tokens,
        cached_tokens=llm_usage.cached_tokens,
        reasoning_tokens=llm_usage.reasoning_tokens,
        cost=0.0
    )
    await es_client.save_document(
        document_id=conversation_turn.turn_id,
        index=CONVERSATION_TURNS_INDEX,
        document=conversation_turn
    )
    logger.info(
        f"""Conversation turn created with turn id {conversation_turn.turn_id} 
        and conversation id {conversation_id}"""
    )
    return conversation_turn

async def create_conversation_summary_doc(
        conversation_id: str,
        user_query: str,
):
    conversation_summary = ConversationSummary(
        conversation_id=conversation_id,
        last_activity=datetime.now(timezone.utc),
        title=user_query,
        summary="",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc)
    )
    await es_client.save_document(
        document_id=conversation_id,
        index=CONVERSATION_SUMMARY_INDEX,
        document=conversation_summary
    )
    logger.info(f"Created conversation summary doc for conversation id {conversation_id}")

async def fetch_conversation_summary(
        conversation_id: str
) -> ConversationSummary:
    es_response = await es_client.get_document_by_id(
        index="recallai-conversation-summaries",
        document_id=conversation_id
    )
    source = es_response["_source"]
    return ConversationSummary(
        conversation_id=source["conversation_id"],
        last_activity=_to_datetime_object(source["last_activity"]),
        title=source["title"],
        summary=source["summary"],
        created_at=_to_datetime_object(source["created_at"]),
        updated_at=_to_datetime_object(source["updated_at"])
    )

async def update_conversation_summary(
        conversation_id: str,
        conversation_history: list[ConversationTurn]
):
    conversation_summary = await fetch_conversation_summary(conversation_id)
    llm_response = await llm_client.get_response(
        model=CONVERSATION_SUMMARY_MODEL,
        instructions=CONVERSATION_SUMMARY_UPDATE_PROMPT,
        input=_create_conversation_summary_input(
            conversation_history,
            conversation_summary.summary
        )
    )
    output_dict = json.loads(llm_response.output_text)
    now = datetime.now(timezone.utc)
    await es_client.update_document(
        index=CONVERSATION_SUMMARY_INDEX,
        document_id=conversation_id,
        updates={
            "last_activity": now,
            "updated_at": now,
            "title": output_dict["conversation_title"],
            "summary": llm_response.output_text
        }
    )
    logger.info(f"Updated conversation summary doc for conversation id {conversation_id}")

async def update_conversation_summary_last_activity(
        conversation_id: str
) -> None:
    now = datetime.now(timezone.utc)
    await es_client.update_document(
        index=CONVERSATION_SUMMARY_INDEX,
        document_id=conversation_id,
        updates={
            "last_activity": now,
            "updated_at": now
        }
    )
    logger.info(f"Updated last activity for conversation id {conversation_id}")

async def fetch_conversation_history_or_raise(
        conversation_id: str,
        limit: Optional[int] = 5
) -> list[ConversationTurn]:
    es_response = await es_client.fetch_conversation_history(conversation_id, size=limit)
    hits = es_response["hits"]["hits"]
    if not hits:
        raise HTTPException(
            status_code=400,
            detail=f"No conversation exists with the given the conversation id: {conversation_id}"
        )
    conversation_history = []
    for hit in hits:
        source = hit["_source"]
        conversation_history.append(ConversationTurn(
            turn_id=source["turn_id"],
            turn_number=source["turn_number"],
            conversation_id=source["conversation_id"],
            user_query=source["user_query"],
            agent_response=source["agent_response"],
            created_at=_to_datetime_object(source["created_at"]),
            model=source["model"],
            input_tokens=source["input_tokens"],
            output_tokens=source["output_tokens"],
            reasoning_tokens=source["reasoning_tokens"],
            cached_tokens=source["cached_tokens"],
            cost=source["cost"]
        ))
    conversation_history.sort(key=lambda turn: turn.turn_number)
    return conversation_history

async def conversations_list(cursor: Optional[datetime] = None) -> dict[str, Any]:
    conversations = await es_client.list_conversation_after_cursor(
        cursor=cursor
    )
    return {
        "size": len(conversations),
        "conversations": conversations,
        "next_cursor": conversations[-1].last_activity if conversations else None
    }

async def delete_conversation(conversation_id: str) -> None:
    await es_client.refresh_indices([CONVERSATION_TURNS_INDEX, MEMORIES_INDEX])
    turn_ids = await es_client.find_document_ids(
        index=CONVERSATION_TURNS_INDEX,
        query={"term": {"conversation_id": conversation_id}}
    )

    # Keep the original turn IDs available if marking the memories must be retried.
    for offset in range(0, len(turn_ids), DELETE_BATCH_SIZE):
        batch = turn_ids[offset:offset + DELETE_BATCH_SIZE]
        await es_client.update_documents(
            index=MEMORIES_INDEX,
            query={"terms": {"source_turn_id": batch}},
            script={
                "source": "ctx._source.source_turn_id = params.deleted_turn_id",
                "params": {"deleted_turn_id": "<deleted>"}
            }
        )

    for offset in range(0, len(turn_ids), DELETE_BATCH_SIZE):
        await es_client.delete_documents(
            index=CONVERSATION_TURNS_INDEX,
            query={"ids": {"values": turn_ids[offset:offset + DELETE_BATCH_SIZE]}}
        )

    await es_client.delete_document(CONVERSATION_SUMMARY_INDEX, conversation_id)
