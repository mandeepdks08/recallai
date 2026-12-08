import logging

from fastapi import FastAPI
from routers.documents import router as documents_router
from routers.query import router as query_router
from routers.conversations import router as conversations_router
from routers.memories import router as memories_router

app = FastAPI()

app.include_router(documents_router)
app.include_router(query_router)
app.include_router(conversations_router)
app.include_router(memories_router)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
