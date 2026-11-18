import os
from io import BytesIO
from typing import Any
from uuid import uuid4

from elasticsearch import AsyncElasticsearch
from elasticsearch.helpers import async_bulk
from fastapi import UploadFile, HTTPException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PyPdfError
from sentence_transformers import SentenceTransformer
from starlette.concurrency import run_in_threadpool

ALLOWED_EXTENSIONS = (".txt", ".md", ".pdf")
FILE_SIZE_LIMIT = 10_000_000

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

es_client = AsyncElasticsearch(
    os.environ["ELASTIC_HOST"],
    ca_certs=os.environ["ELASTIC_CA_CERT"],
    basic_auth=(os.environ["ELASTIC_USER"], os.environ["ELASTIC_PASSWORD"])
)

async def _validate_and_read_file(file: UploadFile) -> tuple[str, bytes]:
    filename = (file.filename or "").lower()
    if not filename.endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=415,
            detail="Unsupported file extension. Supported extensions are - .txt, .md, and .pdf"
        )

    await file.seek(0)
    file_content = await file.read(FILE_SIZE_LIMIT)
    if len(file_content) >= FILE_SIZE_LIMIT:
        raise HTTPException(
            status_code=413,
            detail="File size should be less than 10 MB"
        )

    return filename, file_content

def _parse_file(filename: str, file_content: bytes, document_id: str) -> list[Document]:
    metadata = {"filename": filename, "document_id": document_id}
    if filename.endswith((".txt", ".md")):
        try:
            text = file_content.decode("utf-8")
            documents = [Document(page_content=text, metadata=metadata)]
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=400,
                detail="The file could not be parsed"
            )
    else:
        try:
            reader = PdfReader(BytesIO(file_content))
            documents = [
                Document(
                    page_content=page.extract_text() or "",
                    metadata={
                        **metadata,
                        "page_number": page_number
                    }
                )
                for page_number, page in enumerate(reader.pages, start=1)
            ]
        except PyPdfError as exc:
            raise HTTPException(
                status_code=400,
                detail="The PDF could not be parsed."
            ) from exc
    documents = [doc for doc in documents if doc.page_content.strip()]
    if not documents:
        raise HTTPException(
            status_code=400,
            detail="The file contains no extractable text"
        )
    return documents

async def _store_embeddings(chunks: list[Document], embeddings, document_id: str):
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

    await async_bulk(es_client, actions)


async def ingest_document(file: UploadFile) -> dict[str, Any]:
    filename, file_content = await _validate_and_read_file(file)
    document_id = str(uuid4())
    documents = await run_in_threadpool(
        _parse_file, filename, file_content, document_id
    )
    chunks = await run_in_threadpool(
        splitter.split_documents, documents
    )
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{document_id}:{index}"

    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_model.encode(texts)

    await _store_embeddings(chunks, embeddings, document_id)

    return {"total_chunks": len(chunks), "document_id": document_id}
