from io import BytesIO
from pathlib import Path

from fastapi import UploadFile, HTTPException
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

ALLOWED_EXTENSIONS = (".txt", ".md", ".pdf")
FILE_SIZE_LIMIT = 10_000_000

def raise_if_file_exists(path: Path) -> bool:
    if path.is_file():
        raise HTTPException(
            status_code=400,
            detail="File with this name already exists"
        )
    return False


async def validate_and_read_file(file: UploadFile) -> bytes:
    filename = file.filename or ""
    if not filename.lower().endswith(ALLOWED_EXTENSIONS):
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

    return file_content

def parse_file(filename: str, file_content: bytes, document_id: str) -> list[Document]:
    metadata = {"filename": filename, "document_id": document_id}
    if filename.lower().endswith((".txt", ".md")):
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