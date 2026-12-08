from dataclasses import dataclass, field
from typing import Optional, Any

from openai.types.responses import ResponseUsage

from data_classes.conversation_summary import ConversationSummary
from data_classes.conversation_turn import ConversationTurn
from data_classes.llm_usage import LLMUsage
from data_classes.memory import Memory

@dataclass
class RequestContext:
    user_query: str
    conversation_id: str
    turn_id: str
    conversation_summary: Optional[ConversationSummary]
    conversation_history: list[ConversationTurn] = field(default_factory=list)
    memories: list[Memory] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    llm_usage: LLMUsage = field(default_factory=LLMUsage)
    source_documents: set[str] = field(default_factory=set)

    def update_llm_usage(self, usage: ResponseUsage):
        self.llm_usage.update(usage)
