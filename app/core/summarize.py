import asyncio
import logging

import time
from pydantic import BaseModel, Field
from app.core import llm

from app.config import settings
from app.core.prompts import SUMMARY_PROMPT
from app.db import repository

logger = logging.getLogger(__name__)

_running: dict[int, asyncio.Task] = {}   # cid -> 在跑任务(防抖:在跑不重复起)

class Summary(BaseModel):
    summary: str = Field(description="早期对话滚动摘要,只含事实与诉求")


def compute_boundary(messages, keep_turns: int) -> int | None:
    """新摘要边界 = 倒数第 keep_turns 轮用户消息的前一条消息 id(滑窗从其后接原文)。
    不足 keep_turns 轮 / 边界落在会话开头 → None(本次放弃)。
    messages:按 id 升序的 user/assistant 行(需 .id/.role)。"""
    user_idx = [i for i, messages in enumerate(messages) if messages.role == "user"]
    if len(user_idx) <= keep_turns:
        return None
    cnt = user_idx[-keep_turns]
    if cnt == 0:
        return None
    return messages[cnt - 1].id

async def summarize_dialog(old_summary: str, dialog: str) -> str:
    model = llm.structured(Summary, model=settings.summary_model or None)
    res : Summary = await (SUMMARY_PROMPT | model).ainvoke(
        {"old_summary": old_summary or "(无)", "dialog": dialog}
    )
    return (res.summary or "").strip()

async def run_summarize(conversation_id: int) -> None:
    """任务体:读消息 → 算边界 → 压缩 → 原子更新两字段。异常往外抛,由 done 回调统一 log。"""
    t0 = time.monotonic()
    conversation = await repository.get_conversation(conversation_id)
    if conversation is None:
        return
    messages = await repository.list_dialog_messages(conversation_id)
    if messages is None:
        return
    boundary_id = compute_boundary(messages, keep_turns=settings.keep_turns)
    if boundary_id is None or boundary_id <= conversation.summary_upto_msg_id:
        logger.info("summary skip conv=%s boundary=%s upto=%s",
                    conversation_id, boundary_id, conversation.summary_upto_msg_id)
        return
    seg = [message for message in messages if conversation.summary_upto_msg_id < message.id <= boundary_id]
    dialog = "\n".join(
        f"{'用户' if message.role == 'user' else '客服'}:{message.content}" for message in seg if message.content
    )
    logger.info("summary start conv=%s boundary=%s upto=%s",conversation_id, boundary_id, conversation.summary_upto_msg_id)
    summary = await summarize_dialog(conversation.summary or "", dialog)
    if summary is None:
        raise ValueError("摘要为空, 放弃更新")
    await repository.update_conversation_summary(conversation_id, summary, boundary_id)
    logger.info("summary done conv=%s upto=%s len=%s cost=%.0fms",
                conversation_id, boundary_id, len(summary), (time.monotonic() - t0) * 1000)

async def maybe_schedule_summary(conversation_id: int) -> None:
    """轮结束后调用:新增消息数达阈值且无在跑任务 → create_task 后台跑,不 await(不阻塞回复)。
    本函数在用户回复路径上,任何异常只 log 不外抛(触发条件仍在,下一轮重来)。"""

    try:
        if conversation_id in _running:
            return
        conversation = await repository.get_conversation(conversation_id)
        if conversation is None:
            return
        count_after = repository.count_messages_after(conversation_id, conversation.summary_upto_msg_id)
        if count_after < settings.summary_trigger_messages:
            return
        task = asyncio.create_task(run_summarize(conversation_id))
        _running[conversation_id] = task

        def done(task: asyncio.Task):
            if _running.get(conversation_id) is task:
                _running.pop(conversation_id)
            if not task.cancelled() and task.exception() is not None:
                logger.error("summary failed conversation_id=%s", conversation_id, exc_info=task.exception())

        task.add_done_callback(done)
    except Exception:
        logger.exception("summary trigger check failed conv=%s", conversation_id)


