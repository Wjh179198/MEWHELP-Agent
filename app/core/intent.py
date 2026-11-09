"""意图识别"""
from typing import Literal
from app.core.llm import structured
from app.config import settings

from pydantic import BaseModel, Field
from app.core.prompts import INTENT_CLASSIFY_PROMPT

INTENTS = ("物流", "订单", "商品咨询", "退货退款", "售后", "投诉", "人工", "闲聊", "其他")

class _INTENT(BaseModel):
    intent: Literal["物流", "订单", "商品咨询", "退货退款", "售后", "投诉", "人工", "闲聊", "其他"] = Field(
        description="九类意图之一")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="判断把握 0-1")

async def classify(query: str, history: str = "") -> dict:
    """九类意图 + confidence(ch08 增「人工」:明确要求建工单/转人工)。扁平字段避开 glm 嵌套 502;
    解析失败/越界 → 归「其他」(最保守兜底,替换 ch05 的回退闲聊)。
    模型默认走 settings.intent_model(空则回落 chat_model)——先求准。"""
    model = structured(_INTENT, model=settings.intent_model or None)
    try:
        result: _INTENT = await (INTENT_CLASSIFY_PROMPT | model).ainvoke({"query": query, "history": history or "无"})
    except Exception as e:
        return {"intent": "其他", "confidence": 0}
    intent = result.intent if result.intent in INTENTS else "其他"
    return {"intent": intent, "confidence": float(result.confidence)}