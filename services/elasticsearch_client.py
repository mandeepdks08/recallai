import os
from typing import Any

import numpy as np
from elastic_transport import ObjectApiResponse
from numpy.typing import NDArray
from elasticsearch import AsyncElasticsearch
from elasticsearch.helpers import async_bulk
from langchain_core.documents import Document

class ElasticsearchClient:
    def __int__(self):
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

es_client = ElasticsearchClient()
