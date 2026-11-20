from pydantic import BaseModel

class QueryRequest(BaseModel):
    query: str
    conversation_id: str = ""