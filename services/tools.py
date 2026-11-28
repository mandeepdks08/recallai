from services.documents_search import search_documents

TOOLS_REGISTRY = {
    "search_documents": search_documents
}

AVAILABLE_TOOLS = [
    {
        "type": "function",
        "name": "search_documents",
        "description": "Perform a RAG retrieval over the indexed documents to find chunks related to the user query",
        "parameters": {
            "type": "object",
            "properties": {
                "retrieval_query": {
                    "type": "string",
                    "description": "Raw user query or re-written user query to perform vector search over the indexed documents"
                }
            },
            "required": ["retrieval_query"]
        }
    }
]

