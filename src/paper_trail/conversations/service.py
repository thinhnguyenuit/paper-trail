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
    for turn in turns:
        history.append({"role": "user", "content": turn.user_message})
        history.append({"role": "assistant", "content": turn.assistant_reply})
    history.append({"role": "user", "content": message.msg})
    reply = await client.chat(history, model=message.model)

    # Save only completed turns. A concurrent request may have already used this turn number.
    next_turn = turns[-1].number + 1 if turns else 0
    saved = await repository.append_turn(conversation_id, next_turn, message.msg, reply)
    if not saved:
        raise ConversationConflict

    return ChatResponse(reply=reply, conversation_id=conversation_id)
