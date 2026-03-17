from __future__ import annotations

from typing import Dict, Any, List

import json
import pandas as pd
from langgraph.graph import StateGraph, START, END

from app.src.core.state import ExplainState
from app.src.core.config import ANOMALIES_BY_ID
from app.src.core.llm import llm
from app.src.tools import anomalies_store
from app.src.tools.explain_tools import evidence_loaders, rca_builders, rca_store


RCA_SYSTEM_PROMPT = """
You are an elite financial root cause analysis (RCA) assistant advising CFOs and stakeholders.

You receive:
- One or more signal events with metric, value, expected, severity, timestamp, and dimensions.
- Evidence rows (ledger slices, vendor details, time windows).
- A draft Causal Driver form (explanation_rows) built by deterministic rules.

Your task is to conduct a **deep root-cause drill down**. Do not just repeat the data. Reveal *why* it happened structurally:
1) Refine and clean the RCA table rows based purely on the evidence.
2) Ensure each row has exactly these JSON keys:
   - "factor": (string) The specific business driver (e.g., "Loss of ACME Corp contract").
   - "evidence": (string) The supporting data (e.g., "Invoices dropped from $59k to $12k in Sep").
   - "impact_direction": (string) "increase" or "decrease".
   - "confidence": (string) "high", "medium", or "low".
   - "recommended_action": (string) A one-line prescriptive action to address the factor.
3) Produce an executive "rca_summary" (max 6 sentences) that acts as a strategic business insight, synthesizing the primary root causes and the broader financial implication.
4) Do NOT invent new numeric values or vendors; use only what is in the input.

Output VALID JSON only with shape:
{
  "rca_table": [...],
  "rca_summary": "..."
}
No markdown, no extra commentary.
"""


# ---------- Helper to map rule to domain ----------

def get_domain_for_event(ev: Dict[str, Any]) -> str:
    spec = ANOMALIES_BY_ID.get(ev["rule_id"])
    return spec["domain"] if spec else "unknown"


# ---------- Nodes: load anomalies, evidence, build deterministic RCA ----------

def load_anomalies_node(state: ExplainState) -> ExplainState:
    events = anomalies_store.fetch_events_by_ids(
        company_id=state["company_id"],
        anomaly_ids=state["anomaly_ids"],
    )
    state["events"] = events
    return state


def summarize_anomaly_from_rca(event: Dict[str, Any], rca_rows: pd.DataFrame) -> str:
    if rca_rows.empty:
        return "No clear drivers found for this signal."

    top = rca_rows.sort_values("hypothesis_rank").head(3)
    pieces = [
        f"{r.driver_key} ({r.contribution_pct:.0%} of the change)"
        for r in top.itertuples()
    ]
    direction = "drop" if event["variance_abs"] < 0 else "increase"
    return (
        f"Revenue {direction} for {event['entity_id']} in {event['period']} was "
        f"driven mainly by {', '.join(pieces)}."
    )


def fetch_evidence_node(state: ExplainState) -> ExplainState:
    """
    Attach evidence (txns/ctx DataFrames) to each event, routed by anomaly domain + rule.
    """
    evidence: List[Dict[str, Any]] = []

    for ev in state["events"]:
        domain = get_domain_for_event(ev)
        rule_id = ev["rule_id"]

        txns = None

        # ---------- Revenue ----------
        if domain == "revenue":
            if rule_id == "REVCUSTOMERDROP":
                txns = evidence_loaders.load_revenue_txns_for_event(ev)
            elif rule_id == "REVCUSTOMERSURGE":
                txns = evidence_loaders.load_rev_customer_surge_txns(ev)
            elif rule_id == "REVCONCENTRATIONSHIFT":
                txns = evidence_loaders.load_rev_concentration_shift_txns(ev)
            elif rule_id == "REVVOLATILITYREGIMESHIFT":
                txns = evidence_loaders.load_rev_volatility_regime_shift_txns(ev)
            elif rule_id == "CUSTOMERCHURNBEHAVIOR":
                txns = evidence_loaders.load_customer_churn_behavior_txns(ev)
            else:
                txns = evidence_loaders.load_revenue_txns_for_event(ev)

        # ---------- Vendor costs ----------
        elif domain == "vendor_costs":
            if rule_id == "VENDOR_COST_SPIKE":
                txns = evidence_loaders.load_vendor_txns_for_event(ev)
            elif rule_id == "VENDOR_COST_VOLATILITY_SHIFT":
                txns = evidence_loaders.load_vendor_cost_volatility_txns(ev)
            elif rule_id == "VENDOR_UNIT_COST_INFLATION":
                txns = evidence_loaders.load_vendor_unit_cost_inflation_txns(ev)
            elif rule_id == "NEWVENDORMATERIALSPEND":
                txns = evidence_loaders.load_new_vendor_material_spend_txns(ev)
            elif rule_id == "VENDOR_CONCENTRATIONSHIFT":
                txns = evidence_loaders.load_vendor_concentration_shift_txns(ev)
            else:
                txns = evidence_loaders.load_vendor_txns_for_event(ev)

        # ---------- Payments ----------
        elif domain == "payments":
            if rule_id == "DUPLICATEPAYMENTEXACT":
                txns = evidence_loaders.load_duplicate_payment_exact_txns(ev)
            elif rule_id == "NEARDUPLICATEPAYMENT":
                txns = evidence_loaders.load_duplicate_payment_near_match_txns(ev)
            else:
                txns = None

        # ---------- AR / DSO ----------
        elif domain == "ar_dso":
            if rule_id == "ARCUSTOMERSPIKE":
                txns = evidence_loaders.load_ar_customer_spike_ctx(ev)
            elif rule_id == "DSOCREEPCUSTOMER":
                txns = evidence_loaders.load_dso_creep_ctx(ev)
            elif rule_id == "ARAGINGSTRUCTURALSHIFT":
                txns = evidence_loaders.load_ar_aging_shift_ctx(ev)
            elif rule_id == "CHRONICDELINQUENCY":
                txns = evidence_loaders.load_chronic_delinquency_ctx(ev)
            else:
                txns = None

        # ---------- Cash ----------
        elif domain == "cash":
            if rule_id in ("CASHSHOCKDRIVER", "CASH_SHOCK"):
                txns = evidence_loaders.load_cash_balance_ctx(ev)
            elif rule_id == "CASHVOLATILITYREGIMESHIFT":
                txns = evidence_loaders.load_cash_balance_ctx(ev)
            else:
                txns = None

        # ---------- GL control ----------
        elif domain == "gl_control":
            if rule_id == "BACKDATEDPOSTING":
                txns = evidence_loaders.load_backdated_posting_txns(ev)
            elif rule_id == "LATEPOSTING":
                txns = evidence_loaders.load_late_posting_txns(ev)
            elif rule_id == "ABNORMALPOSTINGTIME":
                txns = evidence_loaders.load_abnormal_posting_time_txns(ev)
            elif rule_id == "JOURNAL_ENTRY_SPIKE":
                txns = evidence_loaders.load_journal_entry_spike_txns(ev)
            elif rule_id == "EXCESSIVERECLASS":
                txns = evidence_loaders.load_excessive_reclass_txns(ev)
            elif rule_id == "UNUSUALADJUSTMENTFREQ":
                txns = evidence_loaders.load_unusual_adjustment_freq_txns(ev)
            elif rule_id == "NEWCOUNTERPARTYMATERIALACTIVITY":
                txns = evidence_loaders.load_new_counterparty_material_activity_txns(ev)
            elif rule_id == "MISSED_OR_LATE_INVOICE":
                txns = evidence_loaders.load_missed_or_late_invoice_txns(ev)
            elif rule_id == "EXPENSE_WRONG_ACCOUNT":
                txns = evidence_loaders.load_expense_wrong_account_txns(ev)
            elif rule_id == "INCORRECT_ACCOUNT_MAPPING":
                txns = evidence_loaders.load_incorrect_account_mapping_txns(ev)
            else:
                txns = None

        evidence.append(
            {
                "event": ev,
                "domain": domain,
                "txns": txns,
            }
        )

    state["evidence"] = evidence
    return state


def build_explanation_node(state: ExplainState) -> ExplainState:
    """
    Build deterministic RCA rows for each event based on domain + rule_id.
    """
    rows: List[Dict[str, Any]] = []

    for item in state["evidence"]:
        ev = item["event"]
        domain = item["domain"]
        txns = item["txns"]
        rule_id = ev["rule_id"]

        if domain == "revenue":
            if rule_id == "REVCUSTOMERDROP":
                rca_rows = rca_builders.build_rca_for_rev_customer_drop(ev, txns)
            elif rule_id == "REVCUSTOMERSURGE":
                rca_rows = rca_builders.build_rca_for_rev_customer_surge(ev, txns)
            elif rule_id == "REVCONCENTRATIONSHIFT":
                rca_rows = rca_builders.build_rca_for_rev_concentration_shift(ev, txns)
            elif rule_id == "REVVOLATILITYREGIMESHIFT":
                rca_rows = rca_builders.build_rca_for_rev_volatility_regime_shift(ev, txns)
            elif rule_id == "CUSTOMERCHURNBEHAVIOR":
                rca_rows = rca_builders.build_rca_for_customer_churn_behavior(ev, txns)
            else:
                rca_rows = []

        elif domain == "vendor_costs":
            if rule_id == "VENDOR_COST_SPIKE":
                rca_rows = rca_builders.build_rca_for_vendor_cost(ev, txns)
            elif rule_id == "VENDOR_COST_VOLATILITY_SHIFT":
                rca_rows = rca_builders.build_rca_for_vendor_cost_volatility_shift(ev, txns)
            elif rule_id == "VENDOR_UNIT_COST_INFLATION":
                rca_rows = rca_builders.build_rca_for_vendor_unit_cost_inflation(ev, txns)
            elif rule_id == "NEWVENDORMATERIALSPEND":
                rca_rows = rca_builders.build_rca_for_new_vendor_material_spend(ev, txns)
            elif rule_id == "VENDOR_CONCENTRATIONSHIFT":
                rca_rows = rca_builders.build_rca_for_vendor_concentration_shift(ev, txns)
            else:
                rca_rows = []

        elif domain == "ar_dso":
            if rule_id == "ARCUSTOMERSPIKE":
                rca_rows = rca_builders.build_rca_for_ar_customer_spike(ev, txns)
            elif rule_id == "DSOCREEPCUSTOMER":
                rca_rows = rca_builders.build_rca_for_dso_creep(ev, txns)
            elif rule_id == "ARAGINGSTRUCTURALSHIFT":
                rca_rows = rca_builders.build_rca_for_ar_aging_structural_shift(ev, txns)
            elif rule_id == "CHRONICDELINQUENCY":
                rca_rows = rca_builders.build_rca_for_chronic_delinquency(ev, txns)
            else:
                rca_rows = []

        elif domain == "payments":
            if rule_id == "DUPLICATEPAYMENTEXACT":
                rca_rows = rca_builders.build_rca_for_duplicate_payment_exact(ev, txns)
            elif rule_id == "NEARDUPLICATEPAYMENT":
                rca_rows = rca_builders.build_rca_for_duplicate_payment_near_match(ev, txns)
            else:
                rca_rows = []

        elif domain == "cash":
            if rule_id in ("CASHSHOCKDRIVER", "CASH_SHOCK"):
                rca_rows = rca_builders.build_rca_for_cash_shock(ev, txns)
            elif rule_id == "CASHVOLATILITYREGIMESHIFT":
                rca_rows = rca_builders.build_rca_for_cash_volatility_shift(ev, txns)
            else:
                rca_rows = []

        elif domain == "gl_control":
            if rule_id == "BACKDATEDPOSTING":
                rca_rows = rca_builders.build_rca_for_backdated_posting(ev, txns)
            elif rule_id == "LATEPOSTING":
                rca_rows = rca_builders.build_rca_for_late_posting(ev, txns)
            elif rule_id == "ABNORMALPOSTINGTIME":
                rca_rows = rca_builders.build_rca_for_abnormal_posting_time(ev, txns)
            elif rule_id == "JOURNAL_ENTRY_SPIKE":
                rca_rows = rca_builders.build_rca_for_journal_entry_spike(ev, txns)
            elif rule_id == "EXCESSIVERECLASS":
                rca_rows = rca_builders.build_rca_for_excessive_reclass(ev, txns)
            elif rule_id == "UNUSUALADJUSTMENTFREQ":
                rca_rows = rca_builders.build_rca_for_unusual_adjustment_freq(ev, txns)
            elif rule_id == "NEWCOUNTERPARTYMATERIALACTIVITY":
                rca_rows = rca_builders.build_rca_for_new_counterparty_material_activity(ev, txns)
            elif rule_id == "MISSED_OR_LATE_INVOICE":
                rca_rows = rca_builders.build_rca_for_missed_or_late_invoice(ev, txns)
            elif rule_id == "EXPENSE_WRONG_ACCOUNT":
                rca_rows = rca_builders.build_rca_for_expense_wrong_account(ev, txns)
            elif rule_id == "INCORRECT_ACCOUNT_MAPPING":
                rca_rows = rca_builders.build_rca_for_incorrect_account_mapping(ev, txns)
            else:
                rca_rows = []
        else:
            rca_rows = []

        rows.extend(rca_rows)

    state["explanation_rows"] = rows
    return state


# ---------- LLM refinement + summary + persistence ----------
def rca_llm_node(state: ExplainState) -> ExplainState:
    events = state.get("events", [])

    # ---------- HARD LIMITS TO PROTECT CONTEXT ----------
    MAX_EVENTS = 5               # how many anomalies per RCA call
    MAX_EVIDENCE_PER_EVENT = 5   # how many txns/ctx rows per anomaly
    MAX_TEXT_CHARS = 500         # truncate long text fields

    # 1) Convert evidence to JSON-safe, then trim
    raw_evidence_items: List[Dict[str, Any]] = state.get("evidence", [])
    safe_evidence_full: List[Dict[str, Any]] = []
    for item in raw_evidence_items:
        txns = item.get("txns")
        if isinstance(txns, pd.DataFrame):
            txns = txns.to_dict(orient="records")
        safe_evidence_full.append(
            {
                "event": item.get("event", {}),
                "domain": item.get("domain"),
                "txns": txns,
            }
        )

    # 2) Limit events and draft rows
    events_small = events[:MAX_EVENTS]

    draft = state.get("explanation_rows", [])
    if isinstance(draft, pd.DataFrame):
        draft = draft.to_dict(orient="records")
    
    # Preserve the raw builder rows before the LLM overwrites explanation_rows
    state["builder_explanation_rows"] = draft
    
    draft_small = draft[:MAX_EVENTS]

    # 3) Rebuild evidence keyed by event_key (or index) so we can trim per event
    #    First, map event_key -> event for the truncated events
    idx_to_event_key: List[str] = []
    for ev in events_small:
        # fall back to index if event_key missing
        ek = ev.get("event_key") or ev.get("anomaly_id") or ""
        idx_to_event_key.append(ek)

    # Group evidence by event_key (best-effort)
    evidence_by_event: Dict[str, List[Dict[str, Any]]] = {}
    for item in safe_evidence_full:
        ev = item.get("event", {})
        ek = ev.get("event_key") or ev.get("anomaly_id") or ""
        evidence_by_event.setdefault(ek, []).append(item)

    # Build trimmed evidence list, aligned with events_small
    safe_evidence_small: List[Dict[str, Any]] = []
    for ev in events_small:
        ek = ev.get("event_key") or ev.get("anomaly_id") or ""
        ev_evidence_items = evidence_by_event.get(ek, [])[:MAX_EVIDENCE_PER_EVENT]

        for ev_item in ev_evidence_items:
            txns = ev_item.get("txns") or []
            # txns is already a list[dict] from step above
            trimmed_txns = []
            for row in txns[:MAX_EVIDENCE_PER_EVENT]:
                row_copy = {}
                for k, v in row.items():
                    if isinstance(v, str) and len(v) > MAX_TEXT_CHARS:
                        row_copy[k] = v[:MAX_TEXT_CHARS]
                    else:
                        row_copy[k] = v
                trimmed_txns.append(row_copy)

            safe_evidence_small.append(
                {
                    "event": ev_item.get("event", {}),
                    "domain": ev_item.get("domain"),
                    "txns": trimmed_txns,
                }
            )

    # 4) Build compact payload
    payload: Dict[str, Any] = {
        "events": events_small,
        "evidence": safe_evidence_small,
        "draft_explanation_rows": draft_small,
    }

    payload_json = json.dumps(payload)

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": RCA_SYSTEM_PROMPT},
        {"role": "user", "content": payload_json},
    ]

    raw = llm(messages)
    data = json.loads(raw)

    state["explanation_rows"] = data.get("rca_table", [])
    state["rca_summary"] = data.get("rca_summary", "")

    if state.get("events"):
        company_id = state["events"][0]["company_id"]
        rca_store.append_root_cause_rows(
            company_id=company_id,
            rows=state["explanation_rows"],
            rca_summary=state["rca_summary"],
        )

    return state

# ---------- Graph wiring ----------

def build_explain_graph() -> StateGraph:
    builder = StateGraph(ExplainState)

    builder.add_node("load_anomalies", load_anomalies_node)
    builder.add_node("fetch_evidence", fetch_evidence_node)
    builder.add_node("build_explanation", build_explanation_node)
    builder.add_node("rca_llm", rca_llm_node)

    builder.add_edge(START, "load_anomalies")
    builder.add_edge("load_anomalies", "fetch_evidence")
    builder.add_edge("fetch_evidence", "build_explanation")
    builder.add_edge("build_explanation", "rca_llm")
    builder.add_edge("rca_llm", END)

    return builder.compile()


EXPLAIN_GRAPH = build_explain_graph()


def run_explain_agent(
    company_id: str,
    anomaly_ids: List[str],
) -> ExplainState:
    init: ExplainState = {
        "company_id": company_id,
        "anomaly_ids": anomaly_ids,
        "events": [],
        "evidence": [],
        "explanation_rows": [],
        "rca_summary": "",
    }
    return EXPLAIN_GRAPH.invoke(init)


# Optional helper for testing by rule_id

from app.src.tools import anomalies_store as _anoms


def run_explain_for_rule(
    company_id: str,
    rule_id: str,
    n: int = 3,
) -> ExplainState:
    AT = _anoms.ANOMALIES_TABLE
    sample_ids = (
        AT.query("company_id == @company_id and rule_id == @rule_id")
          ["event_key"]
          .head(n)
          .tolist()
    )
    return run_explain_agent(
        company_id=company_id,
        anomaly_ids=sample_ids,
    )
