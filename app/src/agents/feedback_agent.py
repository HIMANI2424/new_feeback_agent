from typing import Any, Dict
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, BaseMessage

from app.src.core.state import FeedbackState
from app.src.core.llm import (
    get_default_llm,
    store_feedback_tool, 
    get_feedback_summary_tool,
    set_user_alert_tool,
    suppress_anomaly_tool
)

# We use the default LLM (AzureOpenAI)
llm = get_default_llm()

tools = [
    store_feedback_tool, 
    get_feedback_summary_tool,
    set_user_alert_tool,
    suppress_anomaly_tool
]
tool_node = ToolNode(tools=tools)

def call_feedback_llm(state: FeedbackState) -> Dict[str, Any]:
    system = (
        "You are a feedback collection and alerting agent.\n"
        "Your job is to:\n"
        "1) Interpret the user's rating/comment about an explanation or recommendation.\n"
        "2) If the user explicitly requests to suppress an anomaly (e.g., 'Suppress for Q4', 'Expected this quarter'), call suppress_anomaly.\n"
        "3) If the user requests a monetary or metric alert limit (e.g., 'Only show if above $X'), call set_user_alert.\n"
        "4) Otherwise, call store_feedback to log general feedback.\n"
        "Always call at least one tool."
    )
    msgs: list[BaseMessage] = [
        {"role": "system", "content": system},
    ] + state.get("messages", [])
    ai_msg: AIMessage = llm.bind_tools(tools).invoke(msgs)
    return {"messages": state.get("messages", []) + [ai_msg]}

def collect_feedback_results(state: FeedbackState) -> FeedbackState:
    # Optionally parse ToolMessage responses to keep local list
    feedback_items = state.get("feedback_items", [])
    for m in state.get("messages", []):
        if m.get("role") == "tool" and m.get("name") == "store_feedback":
            # parse m["content"] if you want to cache locally
            ...
    state["feedback_items"] = feedback_items
    return state

graph = StateGraph(FeedbackState)
graph.add_node("llm", call_feedback_llm)
graph.add_node("tools", tool_node)
graph.add_node("collect", collect_feedback_results)

graph.set_entry_point("llm")
graph.add_conditional_edges("llm", tools_condition, {"tools": "tools", "__end__": END})
graph.add_edge("tools", "collect")
graph.add_edge("collect", "llm")  # optional loop if you want multiple tool calls
FEEDBACK_GRAPH = graph.compile()
