import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from starlette.concurrency import run_in_threadpool

class Embedder:
    def __init__(self):
        self._embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    async def encode_document(
            self,
            document_texts: list[str]
    ) -> NDArray[np.float32]:
        return await run_in_threadpool(
            self._embedding_model.encode_document,
            document_texts
        )

    async def encode_query(
            self,
            query: str
    ) -> NDArray[np.float32]:
        return await run_in_threadpool(
            self._embedding_model.encode_query,
            query
        )

embedding_model = Embedder()