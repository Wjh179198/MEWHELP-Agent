from app.kb.documents import Chunk
from app.db import repository
from app.kb import milvus_client
from app.core import embeddinig

async def write_pending(chunks: list[Chunk]) -> list[int]:
    """按顺序把一份文档的chunks 写入MySQL数据库(status=pending)当中 并在同文档内连prev/next 指针"""
    ids: list[int] = []
    for chunk in chunks:
        chunk_id = await repository.insert_knowledge_chunk(
            chunk.category, chunk.questions, chunk.answer,
            chunk.section_path, chunk.content_type,
            chunk.is_key_clause
        )
        ids.append(chunk_id)
    for i, chunk_id in enumerate(ids):
        prev_chunk_id = ids[i - 1] if i > 0 else None
        next_chunk_id = ids[i + 1] if i < len(ids) - 1 else None
        await repository.set_chunk_neighbors(chunk_id, prev_chunk_id, next_chunk_id)
    return ids

def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]

async def vectorize_pending(client=None, batch_size: int = 64, collection: str = milvus_client.COLLECTION) -> int:
    """幂等可重跑:取 pending → 拼 category+questions+answer → 嵌入 + BM25 text → Milvus upsert(PK=id)
    → 回填 vector_id、status=done。
    ch09:client 缺省时在 Milvus 专用线程内惰性创建,upsert/flush 也走 acall——
    server 进程(审核通过写回)与脚本两个场景共用一条安全路径(gRPC 客户端跨线程
    共享在 async server 下会间歇空返回,见 retrieval.py 注)。"""
    knowledge_chunks = await repository.list_pending_chunks()
    done = 0
    for chunks in _batches(knowledge_chunks, batch_size):
        texts = [f"{chunk.category}\n{chunk.questions}\n{chunk.answer}" for chunk in chunks]
        vectors = await embeddinig.embed_texts(texts)
        rows = [
            {"id": chunk.id, "dense": vector, "text": text,
             "question": chunk.questions, "answer": chunk.answer,
             "section_path": chunk.section_path or "", "content_type": chunk.content_type or "",
             "category": chunk.category or ""}
            for chunk, vector, text in zip(chunks, vectors, texts)
        ]

        def work_upsert(rows=rows):
            c = client or milvus_client.get_client()
            milvus_client.ensure_collection(c, collection=collection)
            milvus_client.upsert_vectors(c, rows, collection=collection)
        await milvus_client.acall(work_upsert)
        for chunk in chunks:
            await repository.mark_chunk_vectorized(chunk.id, str(chunk.id))
        done += len(chunks)
    if done:
        def work_flush():
            c = client or milvus_client.get_client()
            milvus_client.flush(c, collection=collection)
        await milvus_client.acall(work_flush)
    return done



