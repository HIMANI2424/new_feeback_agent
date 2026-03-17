# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any

from app.src.agents.conversation_agent import build_conversation_graph
from app.src.agents.detect_agent import run_detect_agent
from app.src.agents.explain_agent import run_explain_agent
from app.src.tools.anomalies_store import get_recent_anomalies, fetch_events_by_ids
from app.src.core.state import ConversationState
from dotenv import load_dotenv
load_dotenv()


CONV_GRAPH = build_conversation_graph()

app = FastAPI(title="Zavvis Anomaly Agents")

class ChatRequest(BaseModel):
    company_id: str
    message: str
    state: Dict[str, Any] | None = None  # ConversationState from previous turn

class ChatResponse(BaseModel):
    reply: str
    state: Dict[str, Any]


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    # reconstruct state or initialize
    state: ConversationState = req.state or {
        "messages": [],
        "zavvis": {"company_id": req.company_id},
        "slots": {"company_id": req.company_id},
    }

    state["messages"].append({"role": "user", "content": req.message})
    new_state = CONV_GRAPH.invoke(state)
    reply = new_state["messages"][-1]["content"]

    return ChatResponse(reply=reply, state=new_state)


class PresentRequest(BaseModel):
    state: Dict[str, Any]


@app.post("/report/html")
def get_html_report(req: PresentRequest):
    # Just return whatever Present agent already put into zavvis.html_report
    state: ConversationState = req.state  # trust client or validate
    zavvis = state.get("zavvis", {})
    html = zavvis.get("html_report", "")
    return {"html_report": html}


# ── Detect endpoint ────────────────────────────────────────────────────────────

class DetectRequest(BaseModel):
    company_id: str


@app.post("/detect")
def run_detection(req: DetectRequest):
    """
    Runs the full detection pipeline for a company and returns all anomaly
    signals including the AI-generated ui_title and ui_description written
    by the format_anomalies_node inside detect_agent.
    """
    state = run_detect_agent(company_id=req.company_id)
    anomalies = state.get("anomaly_events", [])
    return {
        "company_id": req.company_id,
        "count": len(anomalies),
        "signals": anomalies,
    }


# ── Recent signals endpoint ────────────────────────────────────────────────────

@app.get("/signals/recent")
def get_recent_signals(company_id: str, n: int = 10):
    """
    Returns the last `n` anomalies stored in the in-memory ANOMALIES_TABLE
    for the given company_id. Useful for the UI to display signals on load
    without triggering a fresh detection run.
    """
    signals = get_recent_anomalies(company_id=company_id, n=n)
    return {
        "company_id": company_id,
        "count": len(signals),
        "signals": signals,
    }


# ── Explain endpoint (called when user clicks a detect card) ─────────────────

class ExplainRequest(BaseModel):
    company_id: str
    event_key: str  # the composite key from the detect card e.g. "CLOUDCO|ARCUSTOMERSPIKE|2026-02|1"


@app.post("/explain")
def explain_signal(req: ExplainRequest):
    """
    Runs the Explain agent for a single signal selected by the user clicking a detect card.
    Returns a structured response the UI can render directly as the RCA detail panel.

    Flow: Detect card click -> POST /explain -> Explain agent -> RCA detail panel
    """
    # 1. Find the raw signal metadata from the store
    events = fetch_events_by_ids(
        company_id=req.company_id,
        anomaly_ids=[req.event_key],
    )
    signal_meta = events[0] if events else {}

    # 2. Run the full explain pipeline (evidence + LLM RCA)
    explain_state = run_explain_agent(
        company_id=req.company_id,
        anomaly_ids=[req.event_key],
    )

    rca_rows = explain_state.get("explanation_rows", [])
    rca_summary = explain_state.get("rca_summary", "")
    raw_builder_rows = explain_state.get("builder_explanation_rows", [])

    # 3. Build evidence summary bullet points from builder rows
    evidence_bullets: List[str] = []
    for r in (raw_builder_rows or [])[:8]:
        driver = r.get("driver_key") or r.get("factor") or ""
        dim = r.get("driver_dimension") or r.get("evidence") or ""
        val = r.get("driver_value") or ""
        imp = r.get("impact_direction") or ""
        if driver:
            bullet = f"{driver}"
            if val:
                bullet += f": {val}"
            if dim:
                bullet += f" ({dim})"
            if imp:
                bullet += f" → {imp}"
            evidence_bullets.append(bullet)

    # 4. Pull numbers from signal_meta
    variance_abs = signal_meta.get("variance_abs")
    variance_pct = signal_meta.get("variance_pct")
    current_val = signal_meta.get("current_value")
    baseline_val = signal_meta.get("baseline_value")
    period = signal_meta.get("period") or ""
    severity = signal_meta.get("severity", "medium")
    rule_id = signal_meta.get("rule_id") or req.event_key.split("|")[1] if "|" in req.event_key else ""

    # Compute contribution_pct from top RCA row if available
    top_contribution = None
    if rca_rows:
        first = rca_rows[0]
        top_contribution = first.get("contribution_pct") or first.get("confidence") or None

    return {
        "event_key": req.event_key,
        "company_id": req.company_id,
        "rule_id": rule_id,
        "period": period,
        "severity": severity,
        "current_value": current_val,
        "baseline_value": baseline_val,
        "variance_abs": variance_abs,
        "variance_pct": variance_pct,
        # what the UI title card shows
        "ui_title": signal_meta.get("ui_title") or rule_id,
        "ui_description": signal_meta.get("ui_description") or rca_summary,
        # 3-line summary for the panel header
        "rca_summary": rca_summary,
        # evidence breakdown bullet points for the panel body
        "evidence_breakdown": evidence_bullets,
        # full structured RCA table rows
        "rca_table": rca_rows,
        # raw deterministic builder rows
        "builder_rows": raw_builder_rows,
        # top-level contribution highlight
        "top_contribution": top_contribution,
    }


# ── Chat with a pre-selected signal context (follow-up question in the panel) ──

class SignalChatRequest(BaseModel):
    company_id: str
    event_key: str       # the open detect card
    message: str         # user's follow-up question
    state: Dict[str, Any] | None = None


@app.post("/chat/signal")
def chat_with_signal(req: SignalChatRequest):
    """
    Conversational follow-up scoped to a specific signal.
    Called by the 'Ask Conversation Agent' input at the bottom of the detail panel.
    Automatically pre-selects the signal as context so every reply is grounded in that event.
    """
    state: ConversationState = req.state or {
        "messages": [],
        "zavvis": {"company_id": req.company_id},
        "slots": {"company_id": req.company_id},
    }

    # Ensure the signal is pre-selected so the controller uses it
    state["selected_event_key"] = req.event_key
    state["zavvis"]["company_id"] = req.company_id
    state["zavvis"]["selected_event_key"] = req.event_key
    state["messages"].append({"role": "user", "content": req.message})

    new_state = CONV_GRAPH.invoke(state)
    reply = new_state["messages"][-1]["content"]

    return {"reply": reply, "state": new_state}
