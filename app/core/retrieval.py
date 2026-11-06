import re
from shlex import join

from app.config import settings
from app.kb import milvus_client
from app.core import embeddinig
from app.core import rerank

_CLAUSE = re.compile(r"[,，;；?？。]")
_MIN_CLAUSE = 4          # 太短的碎片(「怎么办」)当不了子查询


def split_clauses(query: str) -> list[str]:
    """把一问多意图的问题按标点拆成子句;拆不出两条就原样返回一条。

    「我在新疆下单 80 块钱,运费怎么算,会员的免运费能不能抵」这种一句话问三件事的,
    整句去检索时向量会被主语义带跑,只有一个意图能挤进前排。拆开各查一遍再轮转合并,
    每个意图都能占到名额。注意这招得配精排:子句各自的第一名要够准,合并才有意义,
    没有精排的单路检索拆完反而更吵(评估集实测:重排 +0.02、其余三路 -0.04 到 -0.06)。
    """
    parts = [p.strip() for p in _CLAUSE.split(query) if len(p) >= _MIN_CLAUSE]
    return parts if len(parts) >= 2 else [query]

def _merge_round_robin(lists: list[list[dict]]) -> list[dict]:
    """各子句轮流出一条,按 chunk id 去重;同一小节只留最靠前的那条,重复的挪到后面。"""
    out, seen_id, seen_sec, tail = [], set(), set(), []
    for i in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if i >= len(lst):
                continue
            h = lst[i]
            key = h.get("id") or (h.get("section_path", ""), h.get("question", ""))
            if key in seen_id:
                continue
            seen_id.add(key)
            sec = h.get("section_path") or ""
            if sec in seen_sec:
                tail.append(h)
            else:
                seen_sec.add(sec)
                out.append(h)
    return out + tail

def arrange_head_tail(hits: list[dict]) -> list[dict]:
    if len(hits) < 2:
        return hits
    return [hits[0], *hits[2:], hits[1]]


async def search_knowledge(
    query: str, strategy: str = "hybrid_rerank", top_k: int | None = None,
    category: str | None = None, client=None, collection: str = "knowledge",
    bm25_text: str | None = None, split: bool = True,
) -> list[dict]:
    """strategy: vector | bm25 | hybrid | hybrid_rerank。
    返回最终排序的 hit(hybrid_rerank 含 rerank_score);不做首尾组装(调用侧按需)。

    query:dense 向量化与重排用的标准问法。bm25_text:BM25/sparse 检索文本(默认同 query);
    调用侧传入「标准问法 + 同义词扩展」只作用于 BM25 一侧,不污染 dense query(spec §2)。

    所有 Milvus 同步调用(建集合/检索)经 milvus_client.acall 固定到专用单线程执行,
    客户端也在该线程惰性创建 —— 规避 gRPC 客户端跨线程共享在 async server 下的间歇空返回。
    """
    top_k = top_k or settings.rerank_top_k
    bt = bm25_text or query

    if split and settings.subquery_split:
        clauses = split_clauses(query)
        if len(clauses) >= 2:
            per = [await search_knowledge(clause, strategy=strategy, top_k=top_k,
                                         category=category, client=client,
                                          collection=collection, split=split)
                   for clause in clauses]
            return _merge_round_robin(per)

    if strategy == "bm25":
        def work():
            c = client or milvus_client.get_client()
            milvus_client.ensure_collection(c ,collection=collection)
            return milvus_client.bm25_search(c, bt, top_k, category, collection)
        return await milvus_client.acall(work)

    if strategy == "vector":
        def work():
            c = client or milvus_client.get_client()
            milvus_client.ensure_collection(c ,collection=collection)
            return milvus_client.dense_search(c, bt, top_k, category, collection)
        return await milvus_client.acall(work)

    vector = await embeddinig.embed_query(query)

    def work():
        c = client or milvus_client.get_client()
        milvus_client.ensure_collection(c ,collection=collection)
        return milvus_client.hybrid_search(c, vector, bt, settings.recall_top_k, category, collection)
    hits = await milvus_client.acall(work)

    if strategy == "hybrid":
        return hits[:top_k]

    # 如果是hybrid_rerank则需要再次评估
    docs = [f"{hit["questions"]} {hit["answer"]}" for hit in hits]
    # 利用评估模型评分
    ranked = await rerank.rerank(query, docs, top_n=top_k)
    out = []
    for idx, score in ranked:
        h = dict(hits[idx]);
        h["rerank_score"] = score
        out.append(h)
    return out





