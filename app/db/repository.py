from sqlalchemy import select

import app.db.base as db          # 用模块属性引用,便于测试 monkeypatch async_session
from app.db.model import KnowledgeChunk


# ---- ch03 知识库 chunk / 暂存表 ----

async def insert_knowledge_chunk(
    category: str, question: str, answer: str,
    section_path: str | None = None, content_type: str | None = None,
    is_key_clause: int = 0,
) -> int:
    async with db.async_session() as session:
        row = KnowledgeChunk(
            category=category, questions=question, answer=answer,
            section_path=section_path, content_type=content_type,
            is_key_clause=is_key_clause
        )
        session.add(row)
        await session.commit()
        return row.id

async def list_pending_chunks() -> list[KnowledgeChunk]:
    async with db.async_session() as session:
        result = await session.execute(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.vectorize_status == "pending")
            .order_by(KnowledgeChunk.id)
        )
        return list(result.scalars())

async def set_chunk_neighbors(chunk_id: int, prev_chunk_id: int | None, next_chunk_id: int | None) -> None:
    async with db.async_session() as session:
        row = await session.get(KnowledgeChunk, chunk_id)
        if row is not None:
            row.prev_chunk_id = prev_chunk_id
            row.next_chunk_id = next_chunk_id
            await session.commit()

async def mark_chunk_vectorized(chunk_id: int, vector_id: str) -> None:
    async with db.async_session() as s:
        row = await s.get(KnowledgeChunk, chunk_id)
        if row is not None:
            row.vector_id = vector_id
            row.vectorize_status = "done"
            await s.commit()




