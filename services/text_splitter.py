from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from starlette.concurrency import run_in_threadpool

class TextSplitter:
    def __init__(self):
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120
        )

    async def split_documents(self, documents: list[Document]):
        return await run_in_threadpool(
            self._text_splitter.split_documents,
            documents
        )

text_splitter = TextSplitter()