# app/src/agents/recommend_agent.py

import json
from typing import Any, Dict, List
import uuid

from langgraph.graph import StateGraph, END
from app.src.core.state import RecommendState

def load_playbooks() -> Dict[str, Any]:
    try:
        with open("app/data/playbooks.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"playbooks": [], "default_playbook": {}}

def deterministic_router_node(state: RecommendState) -> Dict[str, Any]:
    """
    Deterministic Rule Engine Layer.
    Maps: (signal_type + metric_domain + primary_driver) -> playbook
    """
    company_id = state.get("company_id")
    event_key = state.get("selected_event_key")
    rca_results = state.get("rca_results", [])
    
    
    if event_key == "NORMAL" or event_key == "NORMAL_WEEK" or not event_key:
        recommendation = {
            "recommendation_id": str(uuid.uuid4()),
            "company_id": company_id,
            "signal_id": event_key or "NORMAL_WEEK",
            "impact_category": "Control Assurance",
            "priority_level": "Routine Monitoring",
            "confidence_score": 1.0,
            "summary": "All monitored financial behaviors remain within expected ranges.",
            "actions": [
                {
                    "action": "No immediate action required. Continue standard operational cadence.",
                    "owner_role": "System",
                    "suggested_timeline_days": 0,
                    "priority": "Low"
                }
            ],
            "economic_context": {
                "estimated_value_at_risk": 0.0,
                "currency": "USD",
                "basis": "No material deviations detected."
            },
            "evidence_refs": []
        }
        current_recs = state.get("recommendations", [])
        current_recs.append(recommendation)
        return {"recommendations": current_recs, "messages": state.get("messages", [])}

    # 1. Extract RCA Object
    target_rca = next((r for r in rca_results if r.get("event_key") == event_key), None)

    domain = "unknown"
    rule_id = "unknown"
    driver_dim = "unknown"
    variance_abs = 0.0

    # Parse Event Key (Format: COMPANY|RULE_ID|PERIOD|ENTITY_ID)
    if event_key:
        parts = event_key.split("|")
        if len(parts) >= 2:
            rule_id = parts[1]

    if target_rca:
        # We attempt to extract the top factor
        rows = target_rca.get("rows", [])
        if rows:
            top_row = rows[0]
            driver_dim_raw = str(top_row.get("driver_dimension", "")).lower()
            factor_raw = str(top_row.get("factor", "")).lower()
            
            # Prioritize clean driver dimension first
            if driver_dim_raw and driver_dim_raw != "none":
                driver_dim = driver_dim_raw
            elif "vendor" in factor_raw:
                driver_dim = "vendor"
            elif "invoice" in factor_raw:
                driver_dim = "invoice"
            elif "payment" in factor_raw:
                driver_dim = "payment"
            elif "customer" in factor_raw:
                driver_dim = "customer"

        # Hardcode domain mappings based on rule_id if not present
        if "REV" in rule_id:
            domain = "revenue"
        elif "VENDOR" in rule_id or "EXPENSE" in rule_id:
            domain = "expense"
        elif "PAYMENT" in rule_id:
            domain = "payments"
        elif "AR" in rule_id or "INVOICE" in rule_id:
            domain = "ar"

        # Attempt to pull variance from anomaly_events natively
    anomaly_events = state.get("anomaly_events", [])
    anomaly_obj = next((e for e in anomaly_events if e.get("event_key") == event_key), {})
    try:
        if anomaly_obj:
            # First try the raw dictionary parsing variance_abs or delta_abs
            raw_val = anomaly_obj.get("variance_abs")
            if raw_val is None:
                raw_val = anomaly_obj.get("delta_abs", 0.0)
            variance_abs = float(raw_val)
        else:
            variance_abs = 0.0
    except (ValueError, TypeError):
        variance_abs = 0.0

    # 2. Match Playbook
    pb_config = load_playbooks()
    playbooks = pb_config.get("playbooks", [])
    default_pb = pb_config.get("default_playbook", {})

    matched_pb = None
    for pb in playbooks:
        trigger = pb.get("trigger", {})
        # Simple AND match on rule_id, domain, and driver
        if (trigger.get("rule_id", "").upper() == rule_id.upper() and
            trigger.get("domain", "").lower() == domain.lower() and
            trigger.get("driver_dimension", "").lower() == driver_dim.lower()):
            matched_pb = pb
            break

    if not matched_pb:
        matched_pb = default_pb

    # 3. Construct Final MVP JSON Output
    recommendation = {
        "recommendation_id": str(uuid.uuid4()),
        "company_id": company_id,
        "signal_id": event_key,
        "impact_category": matched_pb.get("impact_category", "Risk Mitigation"),
        "priority_level": "High" if variance_abs > 10000 else "Medium",
        "confidence_score": 0.9,
        "summary": matched_pb.get("summary", "Unclassified anomaly requires manual review."),
        "actions": matched_pb.get("recommended_actions", []),
        "economic_context": {
            "estimated_value_at_risk": abs(variance_abs),
            "currency": "USD",
            "basis": "Derived from RCA underlying variance magnitude."
        },
        "evidence_refs": [event_key]
    }

    # Append to state recommendations
    current_recs = state.get("recommendations", [])
    current_recs.append(recommendation)

    return {
        "recommendations": current_recs,
        "messages": state.get("messages", [])
    }

# ---------- Graph wiring ----------

graph = StateGraph(RecommendState)
graph.add_node("router", deterministic_router_node)

graph.set_entry_point("router")
graph.add_edge("router", END)

RECOMMEND_GRAPH = graph.compile()
