from dataclasses import dataclass

from openai.types.responses import ResponseUsage

@dataclass
class LLMUsage:
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    cost: float

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.reasoning_tokens = 0
        self.cost = 0.0

    def update(self, usage: ResponseUsage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cached_tokens += usage.input_tokens_details.cached_tokens
        self.reasoning_tokens += usage.output_tokens_details.reasoning_tokens