from langgraph.constants import START, END
from langgraph.graph import StateGraph
from app.graph import node
from app.graph.routing import route_by_intent, confidence_gate, should_continue
from app.graph.state import ConversationState


def _builder() -> StateGraph:
    graph = StateGraph(state_schema=ConversationState)
    graph.add_node("resolve_reference", node.resolve_reference)
    graph.add_node("classify_intent", node.classify_intent)
    graph.add_node("retrieve_knowledge", node.retrieve_knowledge)
    graph.add_node("confidence_check", node.confidence_check)
    graph.add_node("fetch_order", node.fetch_order)
    graph.add_node("retrieve_policy", node.retrieve_policy)
    graph.add_node("main_agent", node.main_agent)
    graph.add_node("agent_tools", node.agent_tools)
    graph.add_node("fallback_reply", node.fallback_reply)
    graph.add_node("complaint_reply", node.complaint_reply)
    graph.add_node("script_reply", node.script_reply)
    graph.add_node("log_node", node.log_node)

    graph.add_edge(START, "resolve_reference")
    graph.add_edge("resolve_reference", "classify_intent")
    graph.add_conditional_edges("classify_intent", route_by_intent, {
        "escalate": "complaint_reply",
        "fallback_script": "script_reply",
        "knowledge": "retrieve_knowledge",
        "refund_flow": "fetch_order",
        "business": "main_agent",
    })

    graph.add_edge("retrieve_knowledge", "confidence_check")
    graph.add_conditional_edges("confidence_check", confidence_gate, {
        "strong": "main_agent",
        "weak": "fallback_reply",
    })
    graph.add_edge("fetch_order", "retrieve_policy")
    graph.add_edge("retrieve_policy", "main_agent")

    # React循环
    graph.add_conditional_edges("main_agent", should_continue, {
        "continue": "agent_tools",
        "stop": "log_node",
    })
    graph.add_edge("agent_tools", "main_agent")

    graph.add_edge("complaint_reply", "log_node")
    graph.add_edge("script_reply", "log_node")
    graph.add_edge("fallback_reply", "log_node")
    graph.add_edge("log_node", END)

    return graph

def build_graph(checkpointer=None):
    return _builder().compile(checkpointer=checkpointer)