from typing import Any
from uuid import uuid4

from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from services.elasticsearch_client import es_client
from services.embedder import embedding_model
from services.file_parser_and_validator import validate_and_read_file, parse_file
from services.text_splitter import text_splitter


async def ingest_document(file: UploadFile) -> dict[str, Any]:
    filename, file_content = await validate_and_read_file(file)
    document_id = str(uuid4())
    documents = await run_in_threadpool(
        parse_file, filename, file_content, document_id
    )

    chunks = await text_splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{document_id}:{index}"

    texts = [chunk.page_content for chunk in chunks]
    embeddings = await embedding_model.encode_document(texts)

    await es_client.store_document_embeddings(chunks, embeddings, document_id)

    return {"total_chunks": len(chunks), "document_id": document_id}
