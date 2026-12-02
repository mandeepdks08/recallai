import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import UploadFile, HTTPException
from starlette.concurrency import run_in_threadpool

from services.elasticsearch_client import es_client
from services.embedder import embedding_model
from services.file_parser_and_validator import validate_and_read_file, parse_file, raise_if_file_exists
from services.text_splitter import text_splitter

logger = logging.getLogger(__name__)
UPLOAD_DIR = Path(__file__).resolve().parents[1] / "ingested_documents"

def _extract_filename(file: UploadFile) -> str:
    filename = file.filename or ""
    if not filename or ("/" in filename or "\\" in filename):
        raise HTTPException(
            status_code=400,
            detail="Filename should be present"
        )
    return filename

def _store_file_in_disk(filename: str, file_content: bytes) -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / filename
    path.write_bytes(file_content)


async def ingest_document(file: UploadFile) -> dict[str, Any]:
    filename = _extract_filename(file)
    await run_in_threadpool(raise_if_file_exists, UPLOAD_DIR / filename)

    file_content = await validate_and_read_file(file)
    document_id = str(uuid4())
    documents = await run_in_threadpool(
        parse_file, filename, file_content, document_id
    )
    await run_in_threadpool(_store_file_in_disk, filename, file_content)
    logger.info(f"Parsed file {filename} and created {len(documents)} documents")

    chunks = await text_splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{document_id}:{index}"
    logger.info(f"Created {len(chunks)} of file {filename}")

    texts = [chunk.page_content for chunk in chunks]
    embeddings = await embedding_model.encode_document(texts)

    await es_client.store_document_embeddings(chunks, embeddings, document_id)
    logger.info(f"Created and stored {len(embeddings)} of file {filename}")

    return {"total_chunks": len(chunks), "document_id": document_id}
