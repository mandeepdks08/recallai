from dataclasses import dataclass
from datetime import datetime

@dataclass
class ConversationTurn:
    turn_id: str
    turn_number: int
    conversation_id: str
    user_query: str
    agent_response: str
    created_at: datetime
    model: str
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cached_tokens: int
    cost: float