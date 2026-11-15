"""LangGraph节点"""
import json
import logging
import re
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.types import interrupt

from app.core.confidence import compute_evidence_confidence, snapshot_from_hits
from app.core.intent import classify
from app.core.llm import get_chat_model
from app.core.observability import tag_intent
from app.core.prompts import SCRIPT_REPLY_OTHER, SCRIPT_REPLY_CHITCHAT, COMPLAINT_REPLY_TEXT, FALLBACK_REPLY_TEXT, \
    REFUND_JUDGE_HINT, AGENT_SYSTEM
from app.core.query_undersatnding import understand
from app.core.retrieval import search_knowledge, arrange_head_tail
from app.db import repository
from app.graph.routing import INTENT_TO_ROUTE

from app.core import memory, selfcheck, retrieval
from app.config import settings

from app.core.coref import resolve
from app.tools import business, registry, engine
from app.core import query_undersatnding

logger = logging.getLogger(__name__)

# 投诉兜底话术
COMPLAINT_REPLY = COMPLAINT_REPLY_TEXT
# 未检索到相关信息时的兜底话术
FALLBACK_REPLY = FALLBACK_REPLY_TEXT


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

# 4+ 位连续数字视作订单号;用 lookaround 而非 \b——CJK 与数字同属 \w,\b 在「订单1001」处不成立
_ORDER_RE = re.compile(r"(?<!\d)(\d{4,})(?!\d)")


def _extract_order_id(text: str) -> str | None:
    """从指代消解或者用户的提问历史中寻找订单号"""
    m = _ORDER_RE.search(text or "")
    return m.group(1) if m else None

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
    res = await classify(query, history_text(state))
    intent, confidence = res["intent"], res["confidence"]
    route = INTENT_TO_ROUTE.get(intent, "business")
    tag_intent(intent, confidence)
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

async def fetch_order(state) -> dict:
    """退款子流程第一步 抽取订单号 缺少订单号或者不是用户自己的订单都interrupt弹订单选择器
    等待前端选resume回填 interrupt之前只做只读操作 防止resume后从头开始执行 确保幂等性"""
    user_id = state.get("user_id")
    order_id = state.get("order_id") or _extract_order_id(
        state.get("resolved_query") or _user_text(state)
    )
    while not business.owns_order(user_id, str(order_id or "")):
        orders = business.list_user_orders(user_id)
        order_id = interrupt({"type": "select_order", "orders": orders})
    data = business.order_snapshot(order_id)
    return {"order_id": order_id, "order_data": data,
            "trace": {"fetch_order": {"order_id": order_id}}}

async def retrieve_policy(state) -> dict:
    """退款子流程需要走检索退款相关政策的节点 通过扩展写出3条友好查询
    基于这3条查询语句检索知识库 每次都从中取出分数最高的hit"""
    base = state.get("resolved_query") or _user_text(state)
    order = state.get("order_data") or {}
    seed = f"{base} {order.get("status", "")}".strip()
    queries = await query_undersatnding.expand_queries(seed)

    merged: dict = {}
    for query in queries:
        for hit in await search_knowledge(query, strategy="hybrid_rerank", bm25_text=query):
            current = merged.get(hit["id"])
            if current is None or current["rerank_score"] < hit["rerank_score"]:
                merged[hit["id"]] = hit
    ranked = sorted(merged.values(), key=lambda x: x["rerank_score"], reverse=True)
    arranged = arrange_head_tail(ranked)
    citations = [
        {"n": i + 1, "id": h["id"], "section_path": h["section_path"],
         "question": h["question"], "answer": h["answer"], "content_type": h["content_type"]}
        for i, h in enumerate(arranged)
    ]
    evidence = "\n".join(f"[{c['n']}] {c['question']}: {c['answer']}" for c in citations)
    return {"evidence": evidence, "citations": citations,
            "trace": {"retrieve_policy": {"queries": queries, "hits": len(ranked)}}}

async def script_reply(state) -> dict:
    """fallback_script 出口:闲聊/其他 兜底话术(零模型),按 intent 分文案——闲聊把话题引回产品,
    其他请用户说具体些。分流后立即命中、不进 Agent。
    (与 ch05 知识路证据弱的 fallback_reply 是两码事,名字相近但不同节点、不同触发点,勿混。)"""
    text = SCRIPT_REPLY_OTHER if state.get("intent") == "其他" else SCRIPT_REPLY_CHITCHAT
    return {"answer": text, "trace": {"route": "fallback_script"}}


async def complaint_reply(state) -> dict:
    """投诉:安抚话术 + 转人工/建工单两个可选项(后端不执行,交前端自选)。"""
    actions = [
        {"type": "transfer_human"},
        {"type": "create_ticket",
         "draft": {"description": _user_text(state), "ticket_type": "投诉"}},
    ]
    return {"answer": COMPLAINT_REPLY, "suggested_actions": actions,
            "trace": {"route": "complaint"}}

async def fallback_reply(state) -> dict:
    """"""
    source = state.get("fallback_source") or "retrieve_low_conf"
    singles = state.get("trace", {}).get("confidence_signals") or {}
    reason = (f"evidence_confidence={state.get('evidence_confidence', 0.0):.3f}"
              f"singles={json.dumps(singles, ensure_ascii=False)}")
    if source == "self_check":
        reason += f"self_check={state.get("trace", {}).get("self_check", "")}"
    walked_retrieval = bool(state.get("fallback_source"))
    snapshot = state.get("retrieved_snapshot") or ([] if walked_retrieval else None)
    # 将兜底记录写进数据库中
    await repository.insert_low_confidence(
        state.get("conversation_id"), _user_text(state), source, reason,
        retrieved_chunks=snapshot,
    )
    return {"answer": FALLBACK_REPLY,
            "suggested_actions": [{"type": "transfer_human"}],
            "trace": {"route": "fallback"}}

async def confidence_check(state) -> dict:
    """置信度兜底(生成前证据闸)的实体节点:留痕门控决策供可观测;
    强/弱的实际分流在其后的条件边 confidence_gate(读 evidence_strong)。"""
    decision = "strong" if state.get("evidence_strong") else "weak"
    return {"trace": {"confidence": decision}}


_KNOWLEDGE_EVIDENCE_HINT = (
    "\n\n## 已检索到的知识证据(请据此作答,每个关键结论后标注来源编号如[1];"
    "证据已给,不要再调用 query_faq;仍可按需调用订单/物流等工具)\n"
    "型号编号逐字复制证据里的写法,证据里没有的型号不要写;带条件的结论要连条件一起说。\n"
)

def _turn_contexts(state) -> str:
    """本轮才有的材料 + 检索证据"""
    parts = []
    ss = memory.summary_system(state.get("summary"))
    if ss is not None:
        parts.append("\n\n" + ss.content)
    if state.get("evidence"):
        parts.append(_KNOWLEDGE_EVIDENCE_HINT + state.get("evidence"))
    if state.get("router") == "refund_flow":
        parts.append(REFUND_JUDGE_HINT + json.dumps(state.get("order_data", {}), ensure_ascii=False))
    return "".join(parts)

TURN_CTX_ID = "turn-ctx"   # 哨兵:日志里据此把注入块跟真实用户消息分开。只能用 id 不能用 name
                           # ——name 会被序列化发给上游,改变请求字节;id 不会。

def _with_turn_context(window: list, turn_ctx: str) -> list:
    """把本轮材料插在滑窗里最后一条用户消息之后。

    插在这个位置而不是整个列表末尾,是为了 ReAct 轮内也能命中前缀缓存:第 2 步的
    [Sys, 用户问, 材料, AI, Tool] 完整包含第 1 步的 [Sys, 用户问, 材料] 作前缀;
    追加到末尾则第 2 步变成 [Sys, 用户问, AI, Tool, 材料],公共前缀只到用户问那条。
    窗口里没有用户消息(极端裁剪回退分支)时退化成追加到末尾,不抛异常。"""
    msg = HumanMessage(turn_ctx, id=TURN_CTX_ID)
    for i in range(len(window) - 1, -1, -1):
        if isinstance(window[i], HumanMessage):
            return [*window[:i + 1], msg, *window[i + 1:]]
    return [*window, msg]

def _agent_messages(state) -> list:
    """拼装顺序固定(ch07):人设+红线 system → 滑窗原文 → 摘要与本轮材料(紧跟用户那句)。

    整条消息列表里**只有一条 SystemMessage**,内容恒为 AGENT_SYSTEM。这不是洁癖:
    上游的 chat template 会把列表里所有 system 消息上提、合并成一个头部块渲染,所以
    「摘要单独放第二条 system」等于把它拼在了 AGENT_SYSTEM 后面,工具 schema 被挤到
    可变内容之后 —— 而 prompt caching 按渲染后的前缀精确匹配,于是整段前缀全 miss。
    实测:无摘要的会话 cache_read=2048,摘要一进 system 就掉到 0。
    摘要因此跟证据一起走用户侧那条消息。

    滑窗=摘要边界锚点切 + trim_messages token 兜底;State 全量历史不动,这里只现拼精简版。"""
    window = memory.build_window(state.get("messages", []),
                                 state.get("summary_upto_msg_id") or 0,
                                 settings.context_window_max_tokens)
    turn_ctx = _turn_contexts(state)
    if turn_ctx:
        window = _with_turn_context(window, turn_ctx)
    return [SystemMessage(AGENT_SYSTEM), *window]

async def main_agent(state) -> dict:
    """ReAct 推理步:调模型(带工具),累加 steps 与 token 消耗。
    注:streaming=True 下 ChatOpenAI 默认不回传 usage_metadata;usage 回传已在
    get_chat_model 统一收口(ch09 stream_usage=True),这里不再单独 bind。"""
    model = get_chat_model(streaming=True).bind_tools([spec.tool for spec in await registry.get_all_specs()])
    messages = _agent_messages(state)
    response: AIMessage = await model.ainvoke(messages)
    usage = response.usage_metadata or {}
    used_tokens = usage.get("total_tokens", 0)
    cached = (usage.get("input_token_details") or {}).get("cache_read", 0) # 缓存命中率
    logger.info("agent_step conv=%s step=%s input=%s cached_read=%s total_tokens=%s",
                state.get("conversation_id"), state.get("step", 0) + 1, usage.get("input_tokens"), cached, used_tokens)
    return {"messages": [response],
            "step": state.get("step", 0) + 1,
            "tokens_used": state.get("tokens_used", 0) + used_tokens}

async def agent_tools(state) -> dict:
    """ReAct 行动步(ch08):一切工具经统一执行引擎。create_ticket(唯一写操作)走确认流——
    参数齐则节点顶部 interrupt 推工单预览(interrupt 前只做纯计算,resume 重跑安全,照 fetch_order
    范式);参数缺则交引擎按「校验拦下」回灌,模型自然向用户追问,不弹卡。
    submit_refund 仍拦成前端退款表单(ch06 语义不变)。"""
    last = state["messages"][-1]
    conversation_id = state.get("conversation_id", 0)
    user_id = state.get("user_id", "")
    # 工具
    specs = {spec.name: spec for spec in await registry.get_all_specs()}

    # 建立工单确认
    ticket_tool_calls = [tool_call for tool_call in last.tool_calls if tool_call["name"] == "create_ticket"]
    first_ticket_tool_call = ticket_tool_calls[0]
    ticket_spec = specs.get("create_ticket")
    decision = None
    if first_ticket_tool_call and ticket_spec is not None and engine.validate_args(ticket_spec, dict(first_ticket_tool_call.get("args") or {})) is None:
        first_args = first_ticket_tool_call["args"]
        decision = interrupt({"type": "confirm_ticket",
                              "preview": {"ticket_type": first_args.get("ticket_type", "咨询"),
                                          "description": first_args.get("description", "")}})


    tool_messages = []
    actions = list(state.get("suggested_actions", []))
    not_owned = False
    for tool_call in last.tool_calls:
        if tool_call["name"] == "submit_refund":
            if not business.owns_order(user_id, str(tool_call["args"].get("order_id") or "")):
                not_owned = True
                tool_messages.append(ToolMessage(
                    content="没有找到这位用户的这笔订单,本次不发起退款。请如实告知没查到,"
                            "并让用户从下面列出的订单里选一笔,不要再调用任何工具。",
                    tool_call_id=tool_call["id"], name="submit_refund", status="error"))
                continue
            actions.append({"type": "refund_form",
                            "draft": {"order_id": tool_call["args"].get("order_id", ""),
                                      "reason": tool_call["args"].get("reason")}})
            tool_messages.append(ToolMessage(
                content="已把『提交退款工单』选项交给用户确认。请用一句话说明这一单可以退款并停止,不要再调用任何工具。",
                tool_call_id=tool_call["id"], name=tool_call["name"], status="success",
            ))
        elif tool_call["name"] == "create_ticket" and decision is not None:
            if tool_call == first_ticket_tool_call:
                if isinstance(decision, dict) and decision.get("confirmed"):
                    run = await engine.execute_tool_call(tool_call, conversation_id, specs, confirmed=True, deny_note=None, user_id=user_id,)
                else:
                    run = await engine.execute_tool_call(tool_call, conversation_id, specs, confirmed=False,
                                                   deny_note="用户在工单预览卡片上点了取消,本次不建单。请勿再发起,除非用户再次明确要求。",
                                                   user_id=user_id,)
                tool_messages.append(run.tool_message)
            else:
                tool_messages.append(ToolMessage(content="一次只处理一个建工单请求,本次调用已忽略。",
                                             tool_call_id=tool_call["id"], name="create_ticket",
                                             status="error"))
        else:
            run = await engine.execute_tool_call(tool_call, conversation_id, specs, deny_note=None, user_id=user_id)
            if tool_call["name"] == "query_order" and not business.owns_order(user_id, order_id=tool_call.get("args", {}).get("order_id") or ""):
                not_owned = True
            tool_messages.append(run.tool_message)
    # 拒绝之后给一条出路:把他名下的单亮出来点选,否则他既查不到,也不知道自己的单号是多少
    if not_owned:
        actions.append({"type": "select_order", "orders": business.list_user_orders(user_id)})
    out = {"messages": tool_messages}
    if actions:
        out["suggested_actions"] = actions
    return out

def resolve_answer(state) -> str:
    """最终答复:确定性节点写在 state['answer'];Agent 答复取最后一条 AIMessage 文本。"""
    if state.get("answer"):
        return state["answer"]
    for m in reversed(state.get("messages", [])):
        if isinstance(m, AIMessage):
            content = m.content
            if isinstance(content, str):
                return content
            return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""

async def log_node(state) -> dict:
    """日志记录:留痕 intent/route/trace(可观测地基),并落 MySQL 一条 assistant 消息(审计)。"""
    logger.info(
        "turn conv=%s intent=%s route=%s resolved=%r trace=%s",
        state.get("conversation_id"), state.get("intent"), state.get("route"),
        state.get("resolved_query"), state.get("trace", {}),
    )
    answer = resolve_answer(state)
    if state.get("conversation_id"):
        await repository.append_message(state["conversation_id"], "assistant",
                                        content=answer or None)
    return {}




