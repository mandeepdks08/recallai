import json
import logging
from typing import Any, AsyncIterator, AsyncGenerator
from uuid import uuid4

from openai.types.responses import ResponseStreamEvent, ResponseUsage

from data_classes.llm_usage import LLMUsage
from prompts import APPLICATION_DETAILS_PROMPT, STREAM_RESPONSE_PROMPT, RAG_DECISION_PROMPT
from rest_models.query import QueryRequest
from openai.types.shared_params import Reasoning

from services.conversations import fetch_conversation_history_or_raise, store_conversation_turn, \
    create_conversation_summary_doc, update_conversation_summary, update_conversation_summary_last_activity
from services.elasticsearch_client import es_client
from services.embedder import embedding_model
from services.llm_client import llm_client

logger = logging.getLogger(__name__)

async def _query_response_llm_call(
        query: str,
        conversation_history: list[dict[str, Any]],
        source_texts: list[str],
        model: str
) -> AsyncIterator[ResponseStreamEvent]:
    reasoning_config: Reasoning = {"effort": "low"}
    instructions = APPLICATION_DETAILS_PROMPT + STREAM_RESPONSE_PROMPT
    return llm_client.get_response_stream(
        model=model,
        instructions=instructions,
        reasoning=reasoning_config,
        input=json.dumps({
            "query": query,
            "history": conversation_history,
            "sources": source_texts
        }),
        store=False
    )

async def _rag_decision_llm_call(
        query: str,
        conversation_history: list[dict[str, Any]],
        model: str
) -> tuple[dict[str, Any], ResponseUsage]:
    reasoning_config: Reasoning = {"effort": "low"}
    instructions = APPLICATION_DETAILS_PROMPT + RAG_DECISION_PROMPT
    response = await llm_client.get_response(
        model=model,
        instructions=instructions,
        reasoning=reasoning_config,
        input=json.dumps({
            "query": query,
            "history": conversation_history
        }),
        store=False
    )
    return json.loads(response.output_text), response.usage

async def _perform_rag_retrieval(retrieval_query: str) -> tuple[set[str], list[str]]:
    query_embedding = await embedding_model.encode_query(retrieval_query)
    knn_search_response = await es_client.knn_search(query_embedding.tolist())
    hits = knn_search_response["hits"]["hits"]
    source_documents = {hit["_source"]["metadata"]["filename"] for hit in hits}
    source_texts = [hit["_source"]["text"] for hit in hits]
    return source_documents, source_texts


async def _update_elasticsearch(
        conversation_id: str,
        conversation_history: list[dict[str, Any]],
        user_query: str,
        agent_response: str,
        model: str,
        llm_usage: LLMUsage
):
    # Create the user-agent turn record
    turn_number = (conversation_history[-1]["turn_number"] + 1) if conversation_history else 1
    await store_conversation_turn(
        conversation_id,
        turn_number,
        user_query,
        agent_response,
        model,
        llm_usage
    )

    # Update conversation summary index
    if turn_number == 1:
        await create_conversation_summary_doc(
            conversation_id,
            user_query,
            agent_response
        )
    elif turn_number % 5 == 0:
        interactions = conversation_history[-4:]
        interactions.append({
            "user_query": user_query,
            "agent_response": agent_response,
            "turn_number": turn_number
        })
        await update_conversation_summary(
            conversation_id,
            interactions
        )
    else:
        await update_conversation_summary_last_activity(conversation_id)


async def answer_query(request: QueryRequest) -> AsyncGenerator[str]:
    query = request.query
    conversation_id = request.conversation_id
    llm_usage = LLMUsage()
    conversation_history = []
    model = "gpt-6-luna"

    if conversation_id:
        conversation_history = await fetch_conversation_history_or_raise(conversation_id)
        logger.info(
            f"""Conversation history fetched for conversation id {conversation_id}, 
            history size: {len(conversation_history)}"""
        )
    else:
        conversation_id = str(uuid4())
        logger.info(f"Conversation id created: {conversation_id}")

    rag_decision, usage = await _rag_decision_llm_call(query, conversation_history, model)
    llm_usage.update(usage)
    source_documents = []
    source_texts = []
    if rag_decision["action"] == "retrieve":
        logger.info(f"RAG Decision: retrieve, retrieval query {rag_decision['retrieval_query']}")
        source_documents, source_texts = await _perform_rag_retrieval(rag_decision["retrieval_query"])

    response_stream = await _query_response_llm_call(
        query,
        conversation_history,
        source_texts,
        model
    )

    agent_response = ""
    async for event in response_stream:
        event_type = event.type
        if event_type == "response.output_text.delta":
            agent_response += event.delta
            yield f"data: {json.dumps({'content': event.delta})}\n\n"
        elif event_type == "response.completed":
            usage = event.response.usage
            if usage:
                llm_usage.update(usage)

    await _update_elasticsearch(
        conversation_id,
        conversation_history,
        query,
        agent_response,
        model,
        llm_usage
    )

    yield f"""data: {json.dumps({
        'status': 'completed',
        'conversation_id': conversation_id,
        'source_documents': list(source_documents) if source_documents else []
    })}\n\n"""

