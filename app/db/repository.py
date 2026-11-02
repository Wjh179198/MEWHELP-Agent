from sqlalchemy import select, func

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

async def list_chunks_by_content_types(content_types) -> list[KnowledgeChunk]:
    """按 content_type 取块(文档类建库材料)。飞轮写回的块 content_type 不在这几类里,
    所以按这个条件取到的就是「来自 data/kb/*.md 的那部分」,补库改文件时只动它们。"""
    async with db.async_session() as session:
        result = await session.execute(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.content_type.in_(list(content_types)))
            .order_by(KnowledgeChunk.id)
        )
        return list(result.scalars())

async def count_chunks_by_status(status: str) -> int:
    async with db.async_session() as s:
        result = await s.execute(
            select(func.count()).select_from(KnowledgeChunk)
            .where(KnowledgeChunk.vectorize_status == status)
        )
        return int(result.scalar_one())

async def count_chunks_by_content_types(content_types) -> int:
    async with db.async_session() as s:
        result = await s.execute(
            select(func.count()).select_from(KnowledgeChunk)
            .where(KnowledgeChunk.content_type.in_(list(content_types)))
        )
        return int(result.scalar_one())




