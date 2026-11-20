from fastapi import APIRouter

from services.conversations import conversations_list, fetch_conversation_history_or_raise

router = APIRouter(prefix="/conversation", tags=["conversation"])

@router.get("/history")
async def fetch_conversation_history(conversation_id: str):
    conversation_history = await fetch_conversation_history_or_raise(conversation_id)
    return {
        "conversation_id": conversation_id,
        "size": len(conversation_history),
        "conversation_history": conversation_history
    }

@router.get("/list")
async def list_conversations():
    conversations = await conversations_list()
    return {"size": len(conversations), "conversations": conversations}
