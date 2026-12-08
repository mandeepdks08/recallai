from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Memory:
    _id: Optional[str]
    memory: str
    source_turn_id: str
    embedding: Optional[list[float]]
    created_at: datetime
    update_at: datetime
