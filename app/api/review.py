"""ch09 审核后台 API:待审队列列表/详情/通过(写回知识库)/驳回。
通过 = 核准答案以 QA chunk 走 ch03 落库流程(write_pending → vectorize_pending 同步),
向量化成功才置「通过」——保证审核页点了通过,下一问就能检索命中(验收 3)。"""
import logging

from fastapi import APIRouter, HTTPException

from app.db import repository
from app.kb import dualwrite
from app.kb.documents import Chunk, is_key
from app.schema.review import ApproveRequest
from app.kb import dualwrite

logger = logging.getLogger(__name__)

router = APIRouter()

async def _write_chunks(chunks: list[Chunk]) -> list[int]:
    return await dualwrite.write_pending(chunks)

async def _vectorize() -> int:
    return await dualwrite.vectorize_pending()

@router.post("/api/review/{review_id}/approve")
async def approve(review_id: int, req: ApproveRequest) -> dict:
    detail = await repository.get_review_detail(review_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="缺口不存在")
    item, _ = detail
    if item.review_status != "待审":
        raise HTTPException(status_code=409, detail=f"当前状态为[{item.review_status}], 不可再审")

    chunk = Chunk(
        category="飞轮沉淀", questions=item.normalized_question, answer=req.approved_answer,
        section_path=f"飞轮沉淀 / {item.normalized_question}", content_type="faq",
        is_key_clause=is_key(item.normalized_question, req.approved_answer),
    )

    chunk_ids: list[int] = []
    try:
        chunk_ids = await _write_chunks([chunk])
        await _vectorize()
    except Exception as e:
        logger.exception("审核回写失败 review=%s(状态保持待审, 可重试)", review_id)
        if chunk_ids:
            try:
                await repository.delete_knowledge_chunks(chunk_ids)
            except Exception as e:
                logger.exception("回滚pending chunk失败 ids=%s(需人工清理)", chunk_ids)
        raise HTTPException(status_code=502, detail="回写知识库失败(检查嵌入上游/Milvus), 状态未变可重试")

    if not await repository.update_review_status(review_id, "通过", approved_answer=req.approved_answer):
        # 并发窗口:KB 已写入但状态被他人先变更——如实报出,不装成功
        logger.warning("审核状态更新落空(并发变更?)review=%s,KB 已写入 %s", review_id, chunk_ids)
        raise HTTPException(status_code=409, detail="状态已被他人变更;知识已写入,请人工核对")
    logger.info("审核通过 review=%s → knowledge_chunks %s(已向量化,下一问可检索)", review_id, chunk_ids)
    return {"ok": True, "chunk_ids": chunk_ids}





