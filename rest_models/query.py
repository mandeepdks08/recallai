from typing import Optional

from pydantic import BaseModel

class QueryRequest(BaseModel):
    query: str
    conversation_id: Optional[str] = None