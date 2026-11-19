from fastapi import FastAPI
from routers.documents import router as documents_router
from routers.query import router as query_router

app = FastAPI()

app.include_router(documents_router)
app.include_router(query_router)

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
