from fastapi import FastAPI
from routers.documents import router as documents_router

app = FastAPI()

app.include_router(documents_router)

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
