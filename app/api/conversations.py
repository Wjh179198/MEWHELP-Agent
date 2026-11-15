from fastapi import APIRouter, HTTPException

from app.db import repository

router = APIRouter()

@router.get("/api/conversations")
async def list_conversations(user_id: str):
    items = await repository.list_conversations(user_id)
    return {"items": items}

@router.get("/api/conversations/{conversations_id}/messages")
async def list_messages(conversations_id: int):
    if await repository.get_conversation(conversations_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    messages = await repository.list_dialog_messages(conversations_id)
    return {"items": [
        {"role": message.role, "content": message.content or "", "created_at": message.created_at.isoformat() if message.created_at else None}
    ] for message in messages}
