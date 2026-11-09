"""LangGraph节点"""
import logging

from langchain_core.messages import HumanMessage

from app.core.confidence import compute_evidence_confidence, snapshot_from_hits
from app.core.intent import classify
from app.core.query_undersatnding import understand
from app.core.retrieval import search_knowledge
from app.graph.routing import INTENT_TO_ROUTE

from app.core import memory, selfcheck, retrieval
from app.config import settings

from app.core.coref import resolve

logger = logging.getLogger(__name__)


def _user_text(state) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return message.content or ""
    return ""

def history_text(state, max_turns: int = 6) -> str:
    """摘要行 + 滑窗内最近若干轮(不含本轮最后一条 human),供 coref/意图读上下文。
    ch07:先按摘要边界切窗再取尾——跨滑窗的指代(「最开始那个订单」)靠摘要行兜住。"""
    messages = memory.build_window(state.get("messages", []),
                                   state.get("summary_upto_msg_id") or 0,
                                   settings.context_window_max_tokens)
    prior = messages[:-1] if messages else []
    lines = []
    for message in prior[-max_turns]:
        role = "用户" if isinstance(message, HumanMessage) else "客服"
        text = message.content if isinstance(message.content, str) else ""
        if text:
            lines.append(f"{role}: {text}")
    body = "\n".join(lines)
    head = memory.summary_line(state.get("summary"))
    return f"{head}\n{body}".strip() if head else body

async def resolve_reference(state) -> dict:
    """指代消解 + Query 改写(合一):吃最近几轮历史把半截话补成完整问句;已完整则透传。
    写 resolved_query,供 classify_intent 与 refund_flow 检索共用(意图识别不再改写)。"""
    query = _user_text(state)
    history = history_text(state)
    logger.info("history_ctx conv=%s(摘要行+滑窗,coref/意图识别)\n%s",
                state.get("conversion_id"), history or "(无历史)")
    resolved = await resolve(query, history)
    mode = "rewrite" if resolved != query else "passthrough"
    return {"resolved_query": resolved, "trace": {"coref": mode}}

async def classify_intent(state) -> dict:
    """意图四件套:八类 + confidence + 「其他」兜底。吃 resolved_query(空则回落原话)+ 最近历史
    判当前意图(应对物流→退款→物流漂移)。把归属出口 route 落进 State(供 _agent_messages 判注入、
    log 留痕;route_by_intent 条件边按同一 INTENT_TO_ROUTE 分流,单一来源不漂移)。"""
    query = state.get("resolved_query") or _user_text(state)
    res = classify(query, )
    intent, confidence = res["intent"], res["confidence"]
    route = INTENT_TO_ROUTE.get(intent, "business")
    # todo ch09:意图进当前 trace 的 metadata+tag,Cost Control 按意图分堆
    return {
        "intent": intent,
        "intent_confidence": confidence,
        "route": route,
    }

async def retrieve_knowledge(state) -> dict:
    """知识类强制检索(复用 ch03/04 检索器):产出编号证据 + 证据强弱信号。
    ch09 把 ch05 最简机械闸升级成正式置信度闸(四信号加权,阈值评估集校准),
    闸位不动:检索后、进 Agent 前。快照规则:只要走了检索就存 Top3 快照——
    闸不过随落池写库;闸都过留在 state 供事后 👎 回捞(踩的往往是「检到了但答砸」)。"""
    query_raw = _user_text(state)
    understanding = await understand(query_raw)
    query = understanding["standard"]
    bm25_text = query + (" " + " ".join(understanding["expanded"] if understanding["expanded"] else ""))

    hits = await search_knowledge(query, strategy="hybrid_rerank", bm25_text=bm25_text)
    conf = compute_evidence_confidence(hits)
    base = {"evidence_confidence": conf.score, "retrieved_snapshot": snapshot_from_hits(hits)}

    if conf.score < settings.evidence_confidence_threshold:
        return {**base, "evidence_strong": False, "fallback_source": "retrieved_low_confidence",
                "trace": {"forced_rag": True, "evidence_confidence": conf.score,
                          "confidence_single": conf.signals}}

    ev_texts = [f"{hit["question"]} {hit["answer"]}" for hit in hits]
    check = await selfcheck.check_sufficent(query, ev_texts)
    if not check["useful"]:
        return {**base, "evidence_strong": False, "fallback_source": "self_check",
                "trace": {"forced_rag": True, "evidence_confidence": conf.score,
                          "confidence_single": conf.signals, "self_check": check["reason"]}}

    arranged = retrieval.arrange_head_tail(hits)
    citations = [
        {"n": i + 1, "id": h["id"], "section_path": h["section_path"],
         "question": h["question"], "answer": h["answer"], "content_type": h["content_type"]}
        for i, h in enumerate(arranged)
    ]
    evidence = "\n".join(f"[{c['n']}] {c['question']}: {c['answer']}" for c in citations)
    return {**base, "evidence_strong": True, "evidence": evidence, "citations": citations,
            "trace": {"forced_rag": True, "evidence_confidence": conf.score,
                      "confidence_signals": conf.signals}}

