"""飞轮"""
import logging

from pydantic import BaseModel, Field

from app.core import llm
from app.core.prompts import FLYWHEEL_NORMALIZE_PROMPT
from app.db import repository

logger = logging.getLogger(__name__)


class NormalizeResult(BaseModel):
    normalized_question: str = Field(description="FAQ 式标准问题")
    matched_question_id: int | None = Field(default=None, description="命中候选 id, 无同类为null")
    ai_suggested_answer: str = Field(default="", description="示例答案备查")


def _chain():
    return FLYWHEEL_NORMALIZE_PROMPT | llm.structured(NormalizeResult)

async def normalize_and_match(raw_question: str, candidates: list[dict]) -> NormalizeResult:
    cand_text = "\n".join(
        f"- id={c['id']}: {c['normalized_question']}" for c in candidates) or "(无候选)"
    return await _chain().ainvoke({"raw_question": raw_question, "candidates": cand_text})

async def process_pending(limit: int = 50) -> dict:
    """扫描未归并的池内问题 逐条标准化+查重 写待审队列并回写归并落点 返回本轮统计"""
    rows = await repository.fetch_unmatched_low_conf(limit)
    status = {"processed": 0, "merged": 0, "creator": 0, "skipped": 0}
    for row in rows:
        fetched = await repository.list_review_candidates(limit=201)
        truncated = len(fetched) > 200
        candidates = fetched[:200]
        try:
            res = await normalize_and_match(row.raw_question, candidates)
        except Exception:
            logger.warning("flywheel 标准化失败 lcq=%s(跳过 下轮重试)", row.id, exc_info=True)
            status["skipped"] += 1
            continue
        mid = res.matched_question_id
        if mid is not None:
            if not any(c["id"] == mid for c in candidates):
                logger.warning("flywheel 幻觉 id=%s lcq=%s(候选里不存在 跳过下轮重试)", mid, row.id)
                status["skipped"] += 1
                continue
            await repository.increment_occurrence(mid)
            status['merged'] += 1
            review_id = mid
        else:
            review_id = await repository.insert_review_item(res.normalized_question, res.ai_suggested_answer or None)
            status['created'] += 1
        await repository.set_matched_review(row.id, review_id)
        status["processed"] += 1
        logger.info("flywheel lcq=%s → review=%s(%s)%s", row.id, review_id,
                    "归并" if mid is not None else "新建",
                    " [候选已截断200,查重覆盖不全]" if truncated else "")
    return status
