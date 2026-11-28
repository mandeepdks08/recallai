from typing import Any

from services.elasticsearch_client import es_client
from services.embedder import embedding_model

async def search_documents(retrieval_query: str) -> dict[str, Any]:
    query_embedding = await embedding_model.encode_query(retrieval_query)
    knn_search_response = await es_client.knn_search(query_embedding.tolist())
    hits = knn_search_response["hits"]["hits"]
    source_documents = {hit["_source"]["metadata"]["filename"] for hit in hits}
    source_texts = [hit["_source"]["text"] for hit in hits]
    return {
        "source_texts": source_texts,
        "source_documents": list(source_documents)
    }