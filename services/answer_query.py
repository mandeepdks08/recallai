import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator
from uuid import uuid4

from fastapi import HTTPException
from openai.types.responses import ResponseStreamEvent, ResponseUsage

from prompts import APPLICATION_DETAILS_PROMPT, STREAM_RESPONSE_PROMPT, RAG_DECISION_PROMPT
from rest_models.query import QueryRequest
from openai.types.shared_params import Reasoning

from services.elasticsearch_client import es_client, ConversationTurn
from services.embedder import embedding_model
from services.llm_client import llm_client

@dataclass
class LLMUsage:
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    cost: float

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.reasoning_tokens = 0
        self.cost = 0.0

    def update(self, usage: ResponseUsage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cached_tokens += usage.input_tokens_details.cached_tokens
        self.reasoning_tokens += usage.output_tokens_details.reasoning_tokens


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

async def _fetch_conversation_history_or_raise(conversation_id: str) -> list[dict[str, Any]]:
    es_response = await es_client.fetch_conversation_history(conversation_id)
    hits = es_response["hits"]["hits"]
    conversation_history = [hit["_source"] for hit in hits]
    if not conversation_history:
        raise HTTPException(
            status_code=400,
            detail="No conversation exists with the given conversation id"
        )
    conversation_history.sort(key=lambda turn: turn["turn_number"])
    return conversation_history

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

async def _perform_rag_retrieval(query: str) -> tuple[set[str], list[str]]:
    query_embedding = await embedding_model.encode_query(query)
    knn_search_response = await es_client.knn_search(query_embedding.tolist())
    hits = knn_search_response["hits"]["hits"]
    source_documents = {hit["_source"]["metadata"]["filename"] for hit in hits}
    source_texts = [hit["_source"]["text"] for hit in hits]
    return source_documents, source_texts

async def answer_query(request: QueryRequest):
    query = request.query
    conversation_id = request.conversation_id
    llm_usage = LLMUsage()
    conversation_history = []
    model = "gpt-6-luna"

    if conversation_id:
        conversation_history = await _fetch_conversation_history_or_raise(conversation_id)
    else:
        conversation_id = str(uuid4())

    rag_decision, usage = await _rag_decision_llm_call(query, conversation_history, model)
    llm_usage.update(usage)
    source_documents = []
    source_texts = []
    if rag_decision["action"] == "retrieve":
        source_documents, source_texts = await _perform_rag_retrieval(query)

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

    yield f"""data: {json.dumps({
        'conversation_id': conversation_id, 
        'source_documents': list(source_documents) if source_documents else []
    })}\n\n"""

    conversation_turn = ConversationTurn(
        turn_id=str(uuid4()),
        turn_number=(conversation_history[-1]["turn_number"]+1) if conversation_history else 1,
        conversation_id=conversation_id,
        user_query=query,
        agent_response=agent_response,
        created_at=datetime.now(timezone.utc),
        model=model,
        input_tokens=llm_usage.input_tokens,
        output_tokens=llm_usage.output_tokens,
        cached_tokens=llm_usage.cached_tokens,
        reasoning_tokens=llm_usage.reasoning_tokens,
        cost=0.0
    )
    await es_client.save_conversation_turn(conversation_turn)

