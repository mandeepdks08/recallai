from dataclasses import dataclass
from datetime import datetime


@dataclass
class ConversationSummary:
    conversation_id: str
    last_activity: datetime
    title: str
    summary: str
    created_at: datetime
    updated_at: datetime