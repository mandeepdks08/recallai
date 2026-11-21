import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from fastapi import HTTPException

from data_classes.conversation_summary import ConversationSummary
from data_classes.conversation_turn import ConversationTurn
from data_classes.llm_usage import LLMUsage
from prompts import APPLICATION_DETAILS_PROMPT, CONVERSATION_SUMMARY_PROMPT
from services.elasticsearch_client import es_client
from services.llm_client import llm_client

CONVERSATION_SUMMARY_UPDATE_PROMPT = APPLICATION_DETAILS_PROMPT + CONVERSATION_SUMMARY_PROMPT
CONVERSATION_SUMMARY_MODEL = "gpt-6-luna"
CONVERSATION_SUMMARY_INDEX = "recallai-conversation-summaries"
CONVERSATION_TURNS_INDEX = "recallai-turns"

logger = logging.getLogger(__name__)

def _create_conversation_summary_input(
        interactions: list[dict[str, Any]],
        current_summary: str
):
    return {
        "interactions": interactions,
        "current_summary": current_summary
    }

async def store_conversation_turn(
        conversation_id: str,
        turn_number: int,
        user_query: str,
        agent_response: str,
        model: str,
        llm_usage: LLMUsage
):
    conversation_turn = ConversationTurn(
        turn_id=str(uuid4()),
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

async def create_conversation_summary_doc(
        conversation_id: str,
        user_query: str,
        agent_response: str
):
    interactions = [
        {
            "user_query": user_query,
            "agent_response": agent_response,
            "turn_number": 1
        }
    ]
    llm_response = await llm_client.get_response(
        model=CONVERSATION_SUMMARY_MODEL,
        instructions=CONVERSATION_SUMMARY_UPDATE_PROMPT,
        input=json.dumps(_create_conversation_summary_input(
            interactions=interactions,
            current_summary=""
        )),
        store=False
    )
    output_dict = json.loads(llm_response.output_text)
    conversation_summary = ConversationSummary(
        conversation_id=conversation_id,
        last_activity=datetime.now(timezone.utc),
        title=output_dict["title"],
        summary=output_dict["summary"],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc)
    )
    await es_client.save_document(
        document_id=conversation_id,
        index=CONVERSATION_SUMMARY_INDEX,
        document=conversation_summary
    )
    logger.info(f"Created conversation summary doc for conversation id {conversation_id}")

async def update_conversation_summary(
        conversation_id: str,
        interactions: list[dict[str, Any]]
):
    conversation_summary = await es_client.fetch_conversation_summary(conversation_id)
    interactions = [
        {
            "user_query": interaction["user_query"],
            "agent_response": interaction["agent_response"],
            "turn_number": interaction["turn_number"]
        }
        for interaction in interactions
    ]
    llm_response = await llm_client.get_response(
        model=CONVERSATION_SUMMARY_MODEL,
        instructions=CONVERSATION_SUMMARY_UPDATE_PROMPT,
        input=json.dumps(_create_conversation_summary_input(
            interactions=interactions,
            current_summary=conversation_summary.summary
        ))
    )
    output_dict = json.loads(llm_response.output_text)
    now = datetime.now(timezone.utc)
    await es_client.update_document(
        index=CONVERSATION_SUMMARY_INDEX,
        document_id=conversation_id,
        updates={
            "last_activity": now,
            "updated_at": now,
            "title": output_dict["title"],
            "summary": output_dict["summary"]
        }
    )
    logger.info(
        f"""Updated conversation summary doc for conversation id {conversation_id},
        interactions length {len(interactions)}"""
    )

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

async def fetch_conversation_history_or_raise(conversation_id: str) -> list[dict[str, Any]]:
    es_response = await es_client.fetch_conversation_history(conversation_id, size=20)
    hits = es_response["hits"]["hits"]
    if not hits:
        raise HTTPException(
            status_code=400,
            detail=f"No conversation exists with the given the conversation id: {conversation_id}"
        )
    conversation_history = [hit["_source"] for hit in hits]
    conversation_history.sort(key=lambda turn: turn["turn_number"])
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
