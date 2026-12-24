from collections.abc import Sequence

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI, InternalServerError, RateLimitError
from openai.types.responses import ResponseInputParam

from paper_trail.integrations.llm.exceptions import LLMInvalidResponse, LLMTimeout, LLMUnavailable
from paper_trail.integrations.llm.schema import ChatMessage


class OllamaOpenAI:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model

    async def chat(self, messages: Sequence[ChatMessage]) -> str:
        response_input: ResponseInputParam = [{"role": item["role"], "content": item["content"]} for item in messages]
        try:
            response = await self.client.responses.create(model=self.model, input=response_input)
        except APITimeoutError as exc:
            raise LLMTimeout from exc
        except (APIConnectionError, RateLimitError, InternalServerError) as exc:
            raise LLMUnavailable from exc
        except APIError as exc:
            raise LLMInvalidResponse from exc

        if response.status != "completed":
            raise LLMInvalidResponse
        reply = response.output_text
        if not reply.strip():
            raise LLMInvalidResponse
        return reply
