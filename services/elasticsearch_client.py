import os
from dataclasses import asdict
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

import numpy as np
from elastic_transport import ObjectApiResponse
from numpy.typing import NDArray
from elasticsearch import AsyncElasticsearch
from elasticsearch.helpers import async_bulk
from langchain_core.documents import Document

from data_classes.conversation_summary import ConversationSummary

def _to_datetime_object(date_time: str) -> datetime:
    return datetime.fromisoformat(
        date_time.replace("Z", "+00:00")
    )

class ElasticsearchClient:
    def __init__(self):
        self._es_client = AsyncElasticsearch(
            os.environ["ELASTIC_HOST"],
            ca_certs=os.environ["ELASTIC_CA_CERT"],
            basic_auth=(os.environ["ELASTIC_USER"], os.environ["ELASTIC_PASSWORD"])
        )

    async def store_document_embeddings(
            self,
            chunks: list[Document],
            embeddings: NDArray[np.float32],
            document_id: str
    ) -> None:
        actions = (
            {
                "_index": "recallai-chunks",
                "_id": f"{document_id}-chunk-{i}",
                "_source": {
                    "document_id": document_id,
                    "text": chunk.page_content,
                    "metadata": chunk.metadata,
                    "embedding": embedding.tolist(),
                },
            }
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        )

        await async_bulk(self._es_client, actions)

    async def knn_search(
            self,
            query_embedding: list[float]
    ) -> ObjectApiResponse[Any]:
        return await self._es_client.search(
            index="recallai-chunks",
            knn={
                "field": "embedding",
                "query_vector": query_embedding,
                "k": 5,
                "num_candidates": 50
            },
            size=5,
            source_includes=["text", "document_id", "metadata"]
        )

    async def fetch_conversation_history(
            self,
            conversation_id: str,
            size: Optional[int] = 20
    ) -> ObjectApiResponse[Any]:
        return await self._es_client.search(
            index="recallai-turns",
            query={
                "bool": {
                    "filter": [
                        {"term": {"conversation_id": conversation_id}}
                    ]
                }
            },
            size=size,
            sort=[
                {"turn_number": "desc"}
            ],
            source_includes=["turn_number", "user_query", "agent_response"]
        )

    async def save_document(
            self,
            *,
            document_id: str,
            index: str,
            document: Any
    ) -> None:
        await self._es_client.index(
            index=index,
            id=document_id if document_id else str(uuid4()),
            document=asdict(document)
        )

    async def list_conversation_after_cursor(
            self,
            *,
            cursor: Optional[datetime] = None
    ) -> list[ConversationSummary]:
        query = {"match_all": {}}
        if cursor:
            query = {
                "range": {
                    "last_activity": {
                        "lt": cursor.isoformat()
                    }
                }
            }

        es_response = await self._es_client.search(
            index="recallai-conversation-summaries",
            query=query,
            size=20,
            sort=[
                {
                    "last_activity": "desc"
                }
            ]
        )

        conversations = []
        for hit in es_response["hits"]["hits"]:
            source = hit["_source"]
            conversations.append(
                ConversationSummary(
                    conversation_id=source["conversation_id"],
                    last_activity=_to_datetime_object(source["last_activity"]),
                    title=source["title"],
                    summary=source["summary"],
                    created_at=_to_datetime_object(source["created_at"]),
                    updated_at=_to_datetime_object(source["updated_at"])
                )
            )

        return  conversations

    async def fetch_conversation_summary(
            self,
            conversation_id: str
    ) -> ConversationSummary:
        es_response = await self._es_client.get(
            index="recallai-conversation-summaries",
            id=conversation_id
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

    async def update_document(
            self,
            index: str,
            document_id: str,
            updates: dict[Any, Any]
    ):
        await self._es_client.update(
            index=index,
            id=document_id,
            doc=updates
        )


    async def update_conversation_summary(
            self,
            document_id: str,
            conversation_summary: ConversationSummary
    ) -> None:
        await self._es_client.update(
            index="recallai-conversation-summaries",
            id=document_id,
            doc=asdict(conversation_summary),
        )

es_client = ElasticsearchClient()
