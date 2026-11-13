import asyncio
import sys
from typing import AsyncIterator

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core import summarize
from app.db import repository
from app.db.model import Message
from app.graph import build

# 会流式吐答复 token 的节点(其余节点的模型调用 token 不进 delta)
ANSWER_NODES = {"main_agent"}
# 确定性节点把答复写在 state['answer'],整块作为 delta 吐出
DETERMINISTIC_ANSWER_NODES = {"script_reply", "complaint_reply", "fallback_reply"}
# 产出编号引用的检索节点(知识路 retrieve_knowledge + 退款政策路 retrieve_policy)
CITATION_NODES = {"retrieve_knowledge", "retrieve_policy"}

DB_URL = "postgresql://langchain_user:123456@127.0.0.1:5432/langchain_db?sslmode=disable"

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

class ConversationNotFound(Exception):
    pass


def _graph_input(user_id: str, message: str, cid: int, msg_id: int,
                 summary: str, summary_upto: int) -> dict:
    # 显式重置每轮的输出通道:checkpointer 按 thread_id 持久化 State,这些无 reducer 的标量
    # 会跨轮残留(如上一轮闲聊/投诉的 answer、建工单可选项串到本轮),须在入口清零。
    # messages 有 add_messages reducer(追加=跨轮历史),不清;steps/tokens_used 是本轮预算。
    # ch07:用户消息带 db-{msg_id} 锚点(滑窗与摘要边界对齐);summary 两字段每轮从库刷新。
    return {"messages": [HumanMessage(message, id=f"db-{msg_id}")], "user_id": user_id,
            "conversation_id": cid, "steps": 0, "tokens_used": 0,
            "answer": "", "suggested_actions": [], "evidence": "",
            "evidence_strong": False, "citations": [],
            "evidence_confidence": 0.0, "fallback_source": "", "retrieved_snapshot": [],
            "resolved_query": "", "intent_confidence": 0.0,
            "order_id": "", "order_data": {},
            "summary": summary, "summary_upto_msg_id": summary_upto,
            "trace": None}  # merge 通道:None=重置哨兵(见 merge_dict),清上一轮 trace 残留


async def _ensure_conversation(user_id: str, conversation_id: int | None) -> tuple[int, str, int]:
    """返回 (cid, summary, summary_upto_msg_id):入口一次库读把 ch07 摘要两字段一并带出。"""
    if conversation_id is None:
        return await repository.create_conversation(user_id), "", 0
    conv = await repository.get_conversation(conversation_id)
    if conv is None:
        raise ConversationNotFound(conversation_id)
    return conversation_id, conv.summary or "", conv.summary_upto_msg_id or 0

def _interrupt_payload(state: dict):
    """从终态提取中断负载(整个 __interrupt__[0].value:含 type + orders/preview 等);
    无中断返回 None。ch08 起中断不止订单选择器,负载透传、消费方按 type 分发。"""
    intr = state.get("__interrupt__")
    if not intr:
        return None
    return intr[0].value

def dedup_actions(actions: list) -> list:
    seen = set()
    out = []
    for action in actions:
        type = action["type"]
        if type not in seen:
            seen.add(type)
        out.append(action)
    return out


class GraphService:
    def __init__(self):
        self.graph = None
        # PostgreSQL 检查点(用于会话管理)
        # AsyncPostgresSaver 必须在运行中的事件循环里创建，因此延迟到 _initialize_agent 中初始化
        self.checkpointer: AsyncPostgresSaver | None = None
        self._checkpointer_pool: AsyncConnectionPool | None = None
        self.initialized_graph = False

    async def initialize_checkpointer(self):
        if self.checkpointer is not None:
            return
        if not DB_URL:
            raise RuntimeError(
                "未配置 PostgreSQL checkpointer，请在 .env 中设置 POSTGRES_URI，"
                "例如 postgresql://user:password@localhost:5432/rag_agent"
            )
        # 如果服务在已经运行的事件循环里才被导入，这里给出明确提示，
        # 避免 psycopg 连接池卡 30 秒后抛 PoolTimeout
        if sys.platform == "win32" and isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop):
            raise RuntimeError(
                "psycopg 异步模式不支持 Windows 的 ProactorEventLoop，"
                "请用 SelectorEventLoop 启动服务："
                "uvicorn.run(..., loop='app.core.event_loop:selector_loop_factory')，"
                "或直接运行 python app/main.py"
            )

        pool = AsyncConnectionPool(
            conninfo=DB_URL,
            min_size=1,
            max_size=10,
            open=False,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )

        try:
            await pool.open()
            checkpointer = AsyncPostgresSaver(pool)
            # 首次运行时自动创建 checkpoint 相关表，已存在时只执行迁移
            await checkpointer.setup()
        except Exception:
            await pool.close()
            raise

        self._checkpointer_pool = pool
        self.checkpointer = checkpointer

    async def close(self) -> None:
        """关闭 PostgreSQL 连接池并释放 Agent 资源"""
        if self._checkpointer_pool is not None:
            await self._checkpointer_pool.close()
            self._checkpointer_pool = None

        self.checkpointer = None
        self.graph = None
        self.initialized_graph = False

    async def initialize_graph(self):
        if self.initialize_graph:
            return
        await self.initialize_checkpointer()
        if self.checkpointer is None or self._checkpointer_pool is None:
            raise RuntimeError()

        self.graph = build.build_graph(checkpointer=self.checkpointer)
        self.initialized_graph = True

    async def get_turn_snapshot(self, conversation_id: int) -> dict:
        """👎 快照尽力回捞(ch09):读该会话 checkpointer 终态,返回最近一轮的用户问题与召回快照。
        调用方拿去比对被踩的 question,对得上才用快照——踩历史消息时快照可能已是别轮的,不硬塞。"""
        await self.initialize_graph()
        configuration = {"configurable": {"thread_id": conversation_id}}
        state = await self.graph.aget_state(configuration)
        values = getattr(state, "values", None) or {}
        question = ""
        for message in reversed(values.get("messages", [])):
            if getattr(message, "type", "") == "human":
                question = message.content if isinstance(message.content, str) else ""
                break
        return {"question": question, "snapshot": values.get("retrieved_snapshot") or {}}

    async def run_turn(self, user_id, message, conversation_id) -> dict:
        """非流式 user消息 """
        await self.initialize_graph()
        conv_id, summary, upto = await _ensure_conversation(user_id, conversation_id)
        message_id = await repository.append_message(conv_id, "user", message)
        configuration = {"configurable": {"thread_id": str(conv_id)},
                         "metadata": {"langfuse_session_id": str(conv_id)}}
        final = await self.graph.ainvoke(
            _graph_input(user_id, message, conv_id, message_id, summary, upto), configuration
        )
        await summarize.maybe_schedule_summary(conv_id)
        return {"conversation_id": conv_id, "state": final, "interrupt": _interrupt_payload(final)}

    async def resume_turn(self, conversation_id, resume_value) -> dict:
        """非流式续跑"""
        await self.initialize_graph()
        if await repository.get_conversation(conversation_id) is None:
            raise ConversationNotFound(conversation_id)
        configuration = {"configurable": {"thread_id": str(conversation_id)}}
        final = self.graph.ainvoke(Command(resume=resume_value), configuration)
        await summarize.maybe_schedule_summary(conversation_id)
        return {"conversation_id": conversation_id, "state": final,
                "interrupt": _interrupt_payload(final)}

    async def stream_events(self, stream_source, conversation_id) -> AsyncIterator[dict]:
        """astream 多模式 → 事件 dict。stream_source 为 _graph_input(...)(新一轮)或 Command(resume=...)(续跑)。
        遇 interrupt(updates 块含 __interrupt__,Task 1 冒烟钉死)→ 吐 interrupt 事件并结束本次流
        (前端点选后走 /api/actions/resume 续流)。"""
        await self.initialize_graph()
        configuration = {"configurable": {"thread_id": str(conversation_id)}}
        actions = []
        async for mode, chunk in self.graph.astream(stream_source,
            configuration, mode_stream=["updates", "messages"]):
            if mode == "messages":
                message, metadata = chunk
                if metadata["langgraph_node"] in ANSWER_NODES:
                    text = message.content if isinstance(message.content, str) else ""
                    if text:
                        yield {"type": "delta", "text": text}
            elif mode == "updates":
                if "__interrupt__" in chunk:
                    payload = chunk["__interrupt__"][0].value
                    ev = {"type": "interrupt", "kind": payload.get("type", ""), "conversation_id": conversation_id}
                    for k in ("orders", "preview"):
                        if payload.get(k) is not None:
                            ev[k] = payload[k]
                    yield ev
                    return
                for node, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    if node in DETERMINISTIC_ANSWER_NODES and update.get("answer"):
                        yield {"type": "delta", "text": update["answer"]}
                    if node in CITATION_NODES and update.get("citations"):
                        yield {"type": "delta", "items": update["citations"]}
                    if node == "agent_tools":
                        for message in update.get("messages", []):
                            name = getattr(message, "name", "")
                            if name and name != "submit_refund":
                                yield {"type": "tool", "name": name}
                        if update.get("suggested_actions"):
                            actions.extend(update["suggested_actions"])
        if actions:
            yield {"type": "actions", "items": dedup_actions(actions)}
        yield {"type": "done", "conversation_id": conversation_id}

    async def stream_turn(self, user_id, message, conversation_id) -> AsyncIterator[dict]:
        """流式:落 user 消息 → astream 多模式 → 事件 dict(供 /api/chat 转 SSE)。"""
        await self.initialize_graph()
        conv_id, summary, upto = await _ensure_conversation(user_id, conversation_id)
        message_id = await repository.append_message(conv_id, "user", message)
        async for event in self.stream_events(_graph_input(user_id, message, conv_id, message_id, summary, upto), conversation_id):
            yield event
        await summarize.maybe_schedule_summary(conversation_id)  # ch07 流吐完再触发(后台跑,不阻塞)

    async def stream_resume(self, conversation_id, resume_value) -> AsyncIterator[dict]:
        """前端点选订单后续跑同一会话的暂停流(Command(resume) 续 astream,事件与 stream_turn 同构)。"""
        await self.initialize_graph()
        if await repository.get_conversation(conversation_id) is None:
            raise ConversationNotFound(conversation_id)
        async for event in self.stream_events(Command(resume=resume_value), conversation_id):
            yield event
        await summarize.maybe_schedule_summary(conversation_id)

graph_service = GraphService()






