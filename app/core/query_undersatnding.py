import logging

from pydantic import Field, BaseModel
from app.core.prompts import QUERY_REWRITE_PROMPT
from app.core.llm import get_chat_model

logger = logging.getLogger(__name__)

class _Rewrite(BaseModel):
    standard: str = Field(description="标准问法")
    expand: list[str] = Field(default_factory=list, description="同义/近义扩展词")

class _Expanded(BaseModel):
    queries: list[str] = Field(default_factory=list, description="严格3条检索友好词")

async def understand(query: str) -> dict:
    """口语→标准问法 + 同义词扩展。扁平字段(list[str],非嵌套对象),避开 glm-5.2 502。
    模型异常则回落原问题、扩展词留空:改写只是让检索更好命中,不是检索的前提条件,
    这一步挂了应该退化成「拿用户原话去查」,不该把整个请求带崩。"""
    model = get_chat_model()
    model_with_structed = QUERY_REWRITE_PROMPT | model.with_structured_output(_Rewrite)

    try:
        rewrite = await model_with_structed.ainvoke({"query": query})
    except Exception as e:
        logger.error(f"query: 改写失败, error: {e}")
        return {"standard": query, "expand": []}
    return {"standard": rewrite["standard"], "expand": rewrite["expand"]}
