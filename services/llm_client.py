from typing import Any, AsyncIterator, Union

from openai import AsyncOpenAI, AsyncStream
from openai.types.responses import Response, ResponseStreamEvent


class LLMClient:
    def __init__(self):
        self._llm_client = AsyncOpenAI()

    async def get_response(self, **kwargs: Any) -> Union[Response, AsyncStream[ResponseStreamEvent]]:
        params = {
            "store": False,
            "stream": False,
            "model": "gpt-6-luna",
            **kwargs
        }
        return await self._llm_client.responses.create(**params)


llm_client = LLMClient()
