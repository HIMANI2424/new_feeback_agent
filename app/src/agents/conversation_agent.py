# app/src/agents/conversation_agent.py

from typing import Dict, Any, List

from langgraph.graph import StateGraph, END

from app.src.core.state import ConversationState, ZavvisState
from app.src.core.state import PresentState  # already used by Present agent
from app.src.core.state import FeedbackState  # <-- make sure this exists in core/state.py

from app.src.core.llm import extract_company_id, extract_context, get_default_llm
from langchain_core.messages import SystemMessage, HumanMessage
import json
from app.src.agents.explain_agent import run_explain_agent
from app.src.agents.detect_agent import run_detect_agent
from app.src.agents.recommend_agent import RECOMMEND_GRAPH
from app.src.agents.present_agent import PRESENT_GRAPH
from app.src.agents.feedback_agent import FEEDBACK_GRAPH
from app.src.tools.anomalies_store import get_recent_anomalies


# ---------- Python-side Detect / Explain ----------

def detect_tool_impl(state: ConversationState, args: dict) -> str:
    """
    Runs Detect, updates state, returns a short text summary for the LLM.
    Falls back to the last 10 stored anomalies if live detection finds nothing.
    """
    zavvis: ZavvisState = state.get("zavvis", {}) or {}
    company_id = zavvis.get("company_id")

    if not company_id:
        return "Could not run Detect: company_id is missing in state."

    top_n = int(args.get("top_n", 100))

    detect_state = run_detect_agent(company_id=company_id)
    anomalies: List[dict] = detect_state.get("anomaly_events", [])[:top_n]

    if not anomalies:
        # Fallback: show the most recent 10 anomalies from the in-memory store
        anomalies = get_recent_anomalies(company_id=company_id, n=10)
        if anomalies:
            zavvis["anomaly_events"] = anomalies
            state["zavvis"] = zavvis
            return (
                f"No new signals detected right now. Showing the {len(anomalies)} most recent "
                f"stored signals for **{company_id}**. Ask me to explain or recommend actions "
                f"for any of them."
            )
        else:
            return f"No signals detected and no stored history found for {company_id}."

    zavvis["anomaly_events"] = anomalies
    state["zavvis"] = zavvis

    return f"Ran Detect and loaded {len(anomalies)} signals into state."


def explain_tool_impl(state: ConversationState, args: dict) -> str:
    """
    Runs Explain, updates state with RCA, returns a short text summary.
    Ignores LLM-provided anomaly_ids and uses state to decide what to explain.
    """
    zavvis: ZavvisState = state.get("zavvis", {}) or {}
    company_id = zavvis.get("company_id")

    if not company_id:
        return "Could not run Explain: company_id is missing in state."

    selected = state.get("selected_event_key")
    if selected:
        anomaly_ids = [selected]
    else:
        events = zavvis.get("anomaly_events", [])
        anomaly_ids = [e.get("event_key") for e in events if e.get("event_key")]

    if not anomaly_ids:
        return "No signals available to explain yet."

    explain_state = run_explain_agent(
        company_id=company_id,
        anomaly_ids=anomaly_ids,
    )

    rows = explain_state.get("explanation_rows", [])
    raw_builder_rows = explain_state.get("builder_explanation_rows", [])
    raw_evidence = explain_state.get("evidence", [])
    
    summary = explain_state.get("rca_summary") or \
        "Generated root cause details for the selected anomalies."

    if rows:
        summary += "\n\n**1. High-Level AI Causal Driver Synthesis:**\n\n"
        summary += "| Factor | Evidence | Impact Direction | Confidence | Recommended Action |\n"
        summary += "| --- | --- | --- | --- | --- |\n"
        for r in rows:
            factor = r.get("factor", r.get("driver_key", "Unknown"))
            evidence = str(r.get("evidence", r.get("driver_dimension", "N/A"))).replace("|", "\\|")
            impact = str(r.get("impact_direction", "N/A")).replace("|", "\\|")
            conf = str(r.get("confidence", "N/A")).replace("|", "\\|")
            action = str(r.get("recommended_action", "N/A")).replace("|", "\\|")
            summary += f"| {factor} | {evidence} | {impact} | {conf} | {action} |\n"

    if raw_builder_rows:
        summary += "\n**2. Raw Deterministic Causal Builders:**\n\n"
        summary += "| Driver Key | Dimension | Value | Impact | Variance |\n"
        summary += "| --- | --- | --- | --- | --- |\n"
        for r in raw_builder_rows[:10]:
            driver = str(r.get("driver_key", "N/A")).replace("|", "\\|")
            dim = str(r.get("driver_dimension", "N/A")).replace("|", "\\|")
            val = str(r.get("driver_value", "N/A")).replace("|", "\\|")
            imp = str(r.get("impact_direction", "N/A")).replace("|", "\\|")
            var = str(r.get("variance_contribution", "N/A")).replace("|", "\\|")
            summary += f"| {driver} | {dim} | {val} | {imp} | {var} |\n"
            
    if raw_evidence:
        summary += "\n**3. Raw Evidence Loader (First 3 txns):**\n\n"
        first_event = raw_evidence[0]
        txns = first_event.get("txns")
        
        # safely handle pandas dataframe or list
        if txns is not None:
            import pandas as pd
            if isinstance(txns, pd.DataFrame) and not txns.empty:
                txns_list = txns.head(3).to_dict(orient="records")
            elif isinstance(txns, list) and len(txns) > 0:
                txns_list = txns[:3]
            else:
                txns_list = []
                
            if txns_list:
                keys = list(txns_list[0].keys())[:5] # show first 5 cols
                summary += "| " + " | ".join(keys) + " |\n"
                summary += "| " + " | ".join(["---"] * len(keys)) + " |\n"
                for t in txns_list:
                    row_vals = [str(t.get(k, "N/A")).replace("|", "\\|") for k in keys]
                    summary += "| " + " | ".join(row_vals) + " |\n"
            else:
                summary += "*No raw transaction rows loaded.*\n"
        else:
            summary += "*No raw transaction rows loaded.*\n"

    rca_results: List[Dict[str, Any]] = zavvis.get("rca_results", []) or []
    for aid in anomaly_ids:
        # JSON-safe the evidence
        safe_evidence = []
        import pandas as pd
        for e in raw_evidence:
            if e.get("event", {}).get("event_key") == aid or True:
                e_copy = dict(e)
                txns = e_copy.get("txns")
                if isinstance(txns, pd.DataFrame):
                    e_copy["txns"] = txns.to_dict(orient="records")
                safe_evidence.append(e_copy)

        rca_results.append(
            {
                "event_key": aid,
                "rows": [r for r in rows if r.get("eventkey") == aid or r.get("anomaly_id") == aid or True],
                "builder_rows": [r for r in raw_builder_rows if r.get("anomaly_id") == aid or True],
                "evidence": safe_evidence,
                "summary": summary,
            }
        )
    zavvis["rca_results"] = rca_results
    state["zavvis"] = zavvis

    return summary


# ---------- Intent classification ----------

def classify_intent(text: str) -> str:
    t = text.lower()
    if "feedback" in t or "thumbs up" in t or "thumbs down" in t:
        return "feedback"
    if "recommend" in t or "measures" in t or "what should we do" in t:
        return "recommend"
    if "explain" in t or "reason" in t or "why" in t:
        return "explain"
    if "present" in t or "report" in t or "html" in t:
        return "present"
    if "detect" in t or "find signals" in t or "analyze" in t or "run detection" in t:
        return "detect"
        
    # User is asking a direct question about the signal/RCA
    if "?" in t or "which" in t or "is this" in t or "how" in t or "are" in t or "percentage" in t or "total" in t:
        return "question"
        
    return "auto"


# ---------- Recommend / Present / Feedback hooks ----------

def run_recommend_agent(state: ConversationState) -> ConversationState:
    zavvis: ZavvisState = state.get("zavvis", {}) or {}
    company_id = zavvis.get("company_id")
    event_key = state.get("selected_event_key")
    rca_results = zavvis.get("rca_results", [])
    anomaly_events = zavvis.get("anomaly_events", [])

    rec_state = RECOMMEND_GRAPH.invoke(
        {
            "messages": state.get("messages", []),
            "company_id": company_id,
            "selected_event_key": event_key,
            "rca_results": rca_results,
            "anomaly_events": anomaly_events,
            "recommendations": [],
        }
    )

    zavvis["recommendations"] = rec_state.get("recommendations", [])
    state["zavvis"] = zavvis
    state["messages"] = rec_state.get("messages", state["messages"])
    return state


def run_present_agent(state: ConversationState) -> ConversationState:
    zavvis: ZavvisState = state.get("zavvis", {}) or {}
    event_key = state.get("selected_event_key")
    rca_results = zavvis.get("rca_results", [])
    recommendations = zavvis.get("recommendations", [])
    anomaly_events = zavvis.get("anomaly_events", [])

    present_state: PresentState = {
        "company_id": zavvis.get("company_id", ""),
        "selected_event_key": event_key or "",
        "rca_results": rca_results,
        "recommendations": recommendations,
        "anomaly_events": anomaly_events,
        "html_report": "",
    }

    out = PRESENT_GRAPH.invoke(present_state)
    zavvis["html_report"] = out.get("html_report", "")
    state["zavvis"] = zavvis
    # Optionally append a short message telling user report is ready
    state.setdefault("messages", []).append(
        {
            "role": "assistant",
            "content": "I generated an HTML report for the selected anomaly.",
        }
    )
    return state


def run_feedback_agent(state: ConversationState) -> ConversationState:
    """
    Map conversation state into FeedbackState and call FEEDBACK_GRAPH.
    """
    zavvis: ZavvisState = state.get("zavvis", {}) or {}
    fb_state: FeedbackState = {
        "company_id": zavvis.get("company_id", ""),
        "event_key": zavvis.get("selected_event_key", ""),
        "messages": state.get("messages", []),  # includes last user feedback message
        "feedback_items": [],
    }
    out = FEEDBACK_GRAPH.invoke(fb_state)

    # Mark feedback collected; keep any messages the feedback agent produced
    zavvis["feedback_collected"] = True
    state["zavvis"] = zavvis
    state["messages"] = out.get("messages", state["messages"])
    return state


# ---------- Controller node ----------

def controller_node(state: ConversationState) -> ConversationState:
    messages = state.get("messages", [])
    last = messages[-1]["content"] if messages else ""

    slots = state.get("slots", {}) or {}
    zavvis = state.get("zavvis", {}) or {}

    # 1) Extract company_id from last user text
    if not slots.get("company_id"):
        company_id = extract_company_id(last)
        if company_id:
            slots["company_id"] = company_id

    # 2) Sync into zavvis
    if slots.get("company_id"):
        zavvis["company_id"] = slots["company_id"]

    state["slots"] = slots
    state["zavvis"] = zavvis

    # 3) Ask for missing IDs
    if not zavvis.get("company_id"):
        state.setdefault("messages", []).append({
            "role": "assistant",
            "content": "Tell me which company_id I should analyze."
        })
        return state

    # 4) Decide: detect / explain / recommend / present / feedback / auto
    action = classify_intent(last)

    if action == "auto":
        if zavvis.get("rca_results"):
            action = "recommend"
        elif zavvis.get("anomaly_events"):
            action = "explain"
        else:
            action = "detect"

    if action == "detect":
        reply = detect_tool_impl(state, {})
        state.setdefault("messages", []).append(
            {"role": "assistant", "content": reply}
        )
        return state

    if action == "explain":
        if not zavvis.get("anomaly_events"):
            detect_tool_impl(state, {})
        reply = explain_tool_impl(state, {})

        # Auto-select biggest revenue-drop anomaly if not already selected
        if not state.get("selected_event_key"):
            events = zavvis.get("anomaly_events", [])
            rev_drops = [
                e for e in events
                if "REVCUSTOMERDROP" in e.get("event_key", "")
            ]
            if rev_drops:
                rev_drops.sort(
                    key=lambda e: abs(e.get("variance_abs", 0.0)),
                    reverse=True,
                )
                state["selected_event_key"] = rev_drops[0]["event_key"]

        state.setdefault("messages", []).append(
            {"role": "assistant", "content": reply}
        )
        return state

    if action == "recommend":
        if not zavvis.get("rca_results"):
            # ensure we have RCA before recommending
            if not zavvis.get("anomaly_events"):
                detect_tool_impl(state, {})
            explain_tool_impl(state, {})

        # if still no selected_event_key, pick biggest REVCUSTOMERDROP
        if not state.get("selected_event_key"):
            events = zavvis.get("anomaly_events", [])
            rev_drops = [
                e for e in events
                if "REVCUSTOMERDROP" in e.get("event_key", "")
            ]
            if rev_drops:
                rev_drops.sort(
                    key=lambda e: abs(e.get("variance_abs", 0.0)),
                    reverse=True,
                )
                state["selected_event_key"] = rev_drops[0]["event_key"]

        state = run_recommend_agent(state)
        state.setdefault("messages", []).append(
            {
                "role": "assistant",
                "content": (
                    "I generated recommended measures and business actions "
                    "for the selected anomaly."
                ),
            }
        )
        return state

    if action == "present":
        # make sure we have everything
        if not zavvis.get("anomaly_events"):
            detect_tool_impl(state, {})
        if not zavvis.get("rca_results"):
            explain_tool_impl(state, {})
        if not zavvis.get("recommendations"):
            state = run_recommend_agent(state)

        if not state.get("selected_event_key"):
            # pick biggest REVCUSTOMERDROP as before
            events = zavvis.get("anomaly_events", [])
            rev_drops = [e for e in events if "REVCUSTOMERDROP" in e.get("event_key", "")]
            if rev_drops:
                rev_drops.sort(key=lambda e: abs(e.get("variance_abs", 0.0)), reverse=True)
                state["selected_event_key"] = rev_drops[0]["event_key"]

        state = run_present_agent(state)
        return state

    if action == "feedback":
        state = run_feedback_agent(state)
        # Feedback agent already produced a message; just return
        return state

    if action == "question":
        # Handle custom follow-up questions
        rca_results = zavvis.get("rca_results", [])
        if rca_results:
            rca_context = json.dumps(rca_results, default=str)
        else:
            rca_context = "No causal drivers have been analyzed yet for this period."
            
        system_prompt = f"""You are an elite financial controller AI assisting an executive. 
The user is asking a specific follow-up question about a financial signal (deviation/exception) recently detected.
Directly answer the question using ONLY the provided underlying evidence and causal drivers provided in this context.
Provide specific percentages, transaction sizes, or entity names exactly as they appear in the data.
Keep your answer highly executive, crisp, and analytical. Do not invent numbers.

Context: 
{rca_context}
"""
        llm = get_default_llm()
        resp = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=last)
        ])
        state.setdefault("messages", []).append({
            "role": "assistant",
            "content": resp.content
        })
        return state

    # Fallback help
    state.setdefault("messages", []).append({
        "role": "assistant",
        "content": (
            "I can detect signals, explain a specific revenue drop, "
            "recommend follow-up measures, generate a report, or record feedback. "
            "What would you like me to do?"
        ),
    })
    return state


# ---------- Optional helper nodes ----------

def list_anomalies_node(state: ConversationState) -> ConversationState:
    zavvis: ZavvisState = state.get("zavvis", {}) or {}
    events = zavvis.get("anomaly_events", [])

    if not events:
        reply = "No signals loaded yet. Try asking me to run detection first."
    else:
        events_sorted = sorted(
            events,
            key=lambda e: e.get("create_date", ""),
            reverse=True,
        )[:20]

        lines = [
            f"{ev.get('anomaly_id', ev['event_key'])}: "
            f"{ev['metric_id']} {ev['period']} "
            f"{ev['entity_type']}={ev['entity_id']} "
            f"variance={ev['variance_abs']} ({ev['variance_pct']:.2f}) "
            f"severity={ev.get('severity', 'medium')}"
            for ev in events_sorted
        ]
        reply = "Here are recent signals:\n" + "\n".join(lines)

    msgs = state.get("messages", [])
    msgs.append({"role": "assistant", "content": reply})
    state["messages"] = msgs
    return state


def select_anomaly_node(state: ConversationState) -> ConversationState:
    slots = state.get("slots", {})
    anomaly_id = slots.get("anomaly_id") or slots.get("event_key")

    if not anomaly_id:
        reply = "Which signal should I select? Please provide its signal_id."
    else:
        zavvis: ZavvisState = state.get("zavvis", {}) or {}
        events = zavvis.get("anomaly_events", [])
        ev = next(
            (e for e in events
             if e.get("anomaly_id") == anomaly_id or e["event_key"] == anomaly_id),
            None,
        )
        if not ev:
            reply = f"Could not find signal {anomaly_id}."
        else:
            state["selected_event_key"] = ev["event_key"]
            reply = (
                f"Selected signal {anomaly_id}. "
                "You can now ask me to explain or recommend measures for this signal."
            )

    msgs = state.get("messages", [])
    msgs.append({"role": "assistant", "content": reply})
    state["messages"] = msgs
    return state


def explain_anomaly_node(state: ConversationState) -> ConversationState:
    zavvis: ZavvisState = state.get("zavvis", {}) or {}
    event_key = state.get("selected_event_key")

    if not event_key:
        msgs = state.get("messages", [])
        msgs.append({"role": "assistant", "content": "Please select an anomaly first."})
        state["messages"] = msgs
        return state

    rca_results: List[Dict[str, Any]] = zavvis.get("rca_results", []) or []
    cached = next((r for r in rca_results if r.get("event_key") == event_key), None)

    if cached:
        summary = cached.get("summary") or \
            "No summary stored for this anomaly yet."
    else:
        summary = (
            "I do not have a cached explanation yet. "
            "Ask me to run explain, or I may already have explained it via tools."
        )

    msgs = state.get("messages", [])
    msgs.append({"role": "assistant", "content": summary})
    state["messages"] = msgs
    return state


# ---------- Graph builder ----------

def build_conversation_graph():
    builder = StateGraph(ConversationState)
    builder.add_node("controller", controller_node)
    builder.set_entry_point("controller")
    builder.add_edge("controller", END)
    return builder.compile()
