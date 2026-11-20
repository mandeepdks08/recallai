import os
from dataclasses import asdict
from typing import Any
from uuid import uuid4

import numpy as np
from elastic_transport import ObjectApiResponse
from numpy.typing import NDArray
from elasticsearch import AsyncElasticsearch
from elasticsearch.helpers import async_bulk
from langchain_core.documents import Document

from data_classes.conversation_turn import ConversationTurn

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
            conversation_id: str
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
            size=20,
            sort=[
                {"turn_number": "desc"}
            ],
            source_includes=["turn_number", "user_query", "agent_response"]
        )

    async def save_conversation_turn(
            self,
            conversation_turn: ConversationTurn
    ) -> None:
        await self._es_client.index(
            index="recallai-turns",
            id=str(uuid4()),
            document=asdict(conversation_turn)
        )

    async def fetch_first_and_last_turn_for_each_conversation_id(self) -> ObjectApiResponse[Any]:
        search_query = {
            "conversations": {
              "terms": {
                "field": "conversation_id",
                "size": 100,
                "order": {
                  "_key": "asc"
                }
              },
              "aggs": {
                "first_turn": {
                  "top_hits": {
                    "size": 1,
                    "sort": [
                      { "turn_number": "asc" }
                    ]
                  }
                },
                "last_turn": {
                  "top_hits": {
                    "size": 1,
                    "sort": [
                      { "turn_number": "desc" }
                    ]
                  }
                }
              }
            }
          }
        return await self._es_client.search(
            index="recallai-turns",
            size=0,
            aggregations=search_query,
        )

es_client = ElasticsearchClient()
