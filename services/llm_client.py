from typing import AsyncIterator, Any

from openai import AsyncOpenAI
from openai.types.responses import ResponseStreamEvent


class LLMClient:
    def __init__(self):
        self._llm_client = AsyncOpenAI()

    async def get_response_stream(self, **kwargs) -> AsyncIterator[ResponseStreamEvent]:
        response_stream = await self._llm_client.responses.create(
            **kwargs,
            stream=True
        )

        async for event in response_stream:
            yield event

llm_client = LLMClient()