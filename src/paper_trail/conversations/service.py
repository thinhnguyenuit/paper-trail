from paper_trail.integrations.llm.client import AIClient


async def handle_conversation(message: str, client: AIClient) -> str:
    response = await client.chat(message=message)
    return response
