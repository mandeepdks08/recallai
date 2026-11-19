import json
from typing import Any, AsyncIterator

from elastic_transport import ObjectApiResponse
from openai.types.responses import ResponseStreamEvent

from rest_models.query import QueryRequest
from services.ingestion import embedding_model, es_client
from openai.types.shared_params import Reasoning

from services.llm_client import llm_client

SYSTEM_PROMPT = """
    You are an LLM inside an AI Agent. I'm providing you the user's query in "query" field and the text chunks that closely match
    the user's query in the "sources" field. You have to answer the user's query only using this information. If the retrieved chunks 
    do not have sufficient information to answer the user's query then simply let the user know that you do not 
    have enough information to answer the user's query. You can use the information shared by user themselves 
    through the query. Any user's request beyond this scope you have to reject politely.   
"""

def _extract_source_documents_and_text(knn_search_response: ObjectApiResponse[Any]) -> tuple[Any, Any]:
    hits = knn_search_response["hits"]["hits"]
    source_documents = {hit["_source"]["metadata"]["filename"] for hit in hits}
    source_texts = [hit["_source"]["text"] for hit in hits]
    return source_documents, source_texts

async def _hit_llm(query: str, source_texts: list[str]) -> AsyncIterator[ResponseStreamEvent]:
    reasoning_config: Reasoning = {"effort": "low"}
    return await llm_client.get_response_stream(
        model="gpt-6-luna",
        instructions=SYSTEM_PROMPT,
        reasoning=reasoning_config,
        input=json.dumps({
            "query": query,
            "sources": source_texts
        }),
        store=False
    )


async def answer_query(request: QueryRequest):
    query = request.query

    # Create query embedding
    query_embedding = await embedding_model.encode_query(query)

    # Search Elasticserach for nearest neighbors
    knn_search_response = await es_client.knn_search(query_embedding.tolist())
    source_documents, source_texts = _extract_source_documents_and_text(knn_search_response)

    # Send texts to LLM along with user query and system prompt
    response_stream = await _hit_llm(query, source_texts=source_texts)

    async for event in response_stream:
        event_type = event.type
        if event_type == "response.output_text.delta":
            yield f"data: {json.dumps({'text': event.delta})}\n\n"

    yield f"data: {json.dumps({'source_documents': list(source_documents)})}\n\n"