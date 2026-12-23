from uuid import uuid4

from paper_trail.conversations.exceptions import ConversationConflict, ConversationNotFound
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.conversations.schema import ChatResponse, Message
from paper_trail.integrations.llm.client import AIClient
from paper_trail.integrations.llm.schema import ChatMessage


async def handle_conversation(message: Message, client: AIClient, repository: ConversationRepository) -> ChatResponse:
    conversation_id = message.conversation_id
    if conversation_id is None:
        conversation_id = uuid4()
        turns = []
    else:
        turns = await repository.get_turns(conversation_id)
        if not turns:
            raise ConversationNotFound

    history: list[ChatMessage] = []
    for user_message, assistant_reply in turns:
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": assistant_reply})
    history.append({"role": "user", "content": message.msg})
    reply = await client.chat(history)

    # Save only completed turns. A concurrent request may have already used this turn number.
    saved = await repository.append_turn(conversation_id, len(turns), message.msg, reply)
    if not saved:
        raise ConversationConflict

    return ChatResponse(reply=reply, conversation_id=conversation_id)
