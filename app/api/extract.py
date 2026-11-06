import logging

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.runnables import Runnable
from app.core.prompts import EXTRACT_PROMPT

from app.core.llm import get_chat_model
from app.schema.extract import AfterSalesTickets, ExtractRequest

logger = logging.getLogger(__name__)

router = APIRouter()

def get_extract() -> Runnable:
    model = get_chat_model()
    return EXTRACT_PROMPT | model.with_structured_output(AfterSalesTickets)

@router.post("/api/extract", response_model=AfterSalesTickets)
async def extract(
    req: ExtractRequest, extractor: Runnable = Depends(get_extract)
) -> AfterSalesTickets:
    try:
        return await extractor.ainvoke(req.text)
    except Exception as exc:
        logger.error("结构化失败")
        raise HTTPException(status_code=502, detail="上游模型暂时不可用, 请稍后重试") from exc