# app/src/agents/detect_agent.py (for example)

from __future__ import annotations

from typing import List, Dict, Any
from datetime import datetime

import pandas as pd
import json
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage

from app.src.core.llm import get_default_llm

from app.src.core.state import DetectState
from app.src.core.config import METRIC_THRESHOLDS
from app.src.tools.metrics import METRIC_MART
from app.src.tools.ledger_demo import build_demo_payments_ledger
from app.src.tools.posting_ledger import build_posting_ledger_for_company
from app.src.tools.anomalies_store import append_anomalies, normalize_events
from app.src.tools.data_loader import (
    load_journal_entries,
    load_bills,
    load_invoices,
    load_gl_entries,
    load_account_mapping_runs,
)

import app.src.tools.detect_rules_revenue as rev_rules
import app.src.tools.detect_rules_vendor_cost as cost_rules
import app.src.tools.detect_rules_ar_dso as ar_rules
import app.src.tools.detect_rules_payments as pay_rules
import app.src.tools.detect_rules_cash as cash_rules
import app.src.tools.detect_rules_b_payments as b_pay_rules
from app.src.tools import detect_rules_b_posting as b_post
import app.src.tools.detect_rules_b_journal as b_journal
import app.src.tools.detect_rules_b_counterparty as b_counter
import app.src.tools.detect_rules_b_invoice as b_invoice
import app.src.tools.detect_rules_b_expense as b_expense
import app.src.tools.detect_rules_b_mapping as b_mapping


# -------------------------------------------------------------------
# Tiny posting-ledger loader (for B3–B5 demo) + invoices/bills for B9
# -------------------------------------------------------------------

def _load_tiny_journal_entries(company_id: str) -> pd.DataFrame:
    je = load_journal_entries().copy()
    return je[je["company_id"] == company_id].copy()


def _load_tiny_bills(company_id: str) -> pd.DataFrame:
    bills = load_bills().copy()
    return bills[bills["company_id"] == company_id].copy()


def _load_tiny_invoices(company_id: str) -> pd.DataFrame:
    invoices = load_invoices().copy()
    return invoices[invoices["company_id"] == company_id].copy()


def load_tiny_ledger_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")

    je = _load_tiny_journal_entries(company_id)
    bills = _load_tiny_bills(company_id)
    invoices = _load_tiny_invoices(company_id)
    print("tiny filtered shapes:", je.shape, bills.shape, invoices.shape)

    state["journal_entries"] = je
    state["bills"] = bills
    state["invoices"] = invoices

    state["close_calendar"] = pd.DataFrame(
        [{"company_id": company_id, "period": "2024-01", "close_date": "2024-01-10"}]
    )
    return state


def load_state_memory_node(state: DetectState) -> DetectState:
    """
    Simulates loading State Memory for the company.
    State Memory contextualizes Metric Mart logic, allowing rules to compare 
    current behavior to learned historical baselines rather than static thresholds.
    """
    company_id = state.get("company_id", "CLOUDCO")
    
    # In a full implementation, this would fetch from a state_memory store (e.g. Postgres or vector DB).
    # For now, we initialize an empty list to represent no prior anomalous states.
    state["state_memory_events"] = []
    
    print(f"Loaded State Memory for {company_id}.")
    return state


# -------------------------------------------------------------------
# Class A nodes
# -------------------------------------------------------------------

def revenue_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events: List[Dict[str, Any]] = state.get("anomaly_events", [])

    rev_by_cust = rev_rules.build_revenue_by_customer_from_overall(METRIC_MART, company_id)
    rev_by_cust = rev_by_cust.sort_values(["entity_id", "period"]).copy()
    rev_by_cust["dimension_key"] = rev_by_cust.apply(
        lambda r: f"{r['entity_type']}:{r['entity_id']}", axis=1
    )

    cfg = METRIC_THRESHOLDS["revenue_by_customer"]

    raw = rev_rules.detect_rev_customer_drop_simple(
        rev_by_cust,
        window=3,
        min_abs=cfg["min_abs"],
        min_pct=cfg["min_pct"],
    )

    rows = normalize_events(
        raw,
        domain="revenue",
        klass="A",
        metric_id_default="revenuebycustomer",
        entity_type_default="customer",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def revenue_surge_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    rev_by_cust = rev_rules.build_revenue_by_customer_from_overall(METRIC_MART, company_id)
    rev_by_cust = rev_by_cust.sort_values(["entity_id", "period"]).copy()
    cfg = METRIC_THRESHOLDS["revenue_by_customer"]

    raw = rev_rules.detect_rev_customer_surge_simple(
        rev_by_cust,
        window=3,
        min_abs=cfg["min_abs"],
        min_pct=cfg["min_pct"],
    )

    rows = normalize_events(
        raw,
        domain="revenue",
        klass="A",
        metric_id_default="revenuebycustomer",
        entity_type_default="customer",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def revenue_concentration_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = rev_rules.detect_rev_concentration_shift(
        METRIC_MART,
        company_id=company_id,
        window=3,
        min_share_shift=0.05,
    )

    rows = normalize_events(
        raw,
        domain="revenue",
        klass="A",
        metric_id_default="revenueconcentration",
        entity_type_default="customer",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def revenue_volatility_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = rev_rules.detect_rev_volatility_regime_shift(
        METRIC_MART,
        company_id=company_id,
        hist_window=12,
        recent_window=3,
        volatility_ratio_threshold=2.0,
    )

    rows = normalize_events(
        raw,
        domain="revenue",
        klass="A",
        metric_id_default="revenuebycustomer",
        entity_type_default="customer",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def revenue_churn_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = rev_rules.detect_customer_churn_behavior(
        METRIC_MART,
        company_id=company_id,
        baseline_months_back=7,
        baseline_window=6,
        churn_threshold_pct=0.10,
        min_baseline_value=1000.0,
    )

    rows = normalize_events(
        raw,
        domain="revenue",
        klass="A",
        metric_id_default="revenuebycustomer",
        entity_type_default="customer",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def cost_spike_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = cost_rules.detect_vendor_cost_spike(
        METRIC_MART,
        company_id=company_id,
        baseline_window=6,
        spike_ratio_threshold=1.50,
        min_baseline_value=1000.0,
    )

    rows = normalize_events(
        raw,
        domain="vendor_costs",
        klass="A",
        metric_id_default="vendorcostbyvendor",
        entity_type_default="vendor",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def cost_volatility_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = cost_rules.detect_vendor_cost_volatility_shift(
        METRIC_MART,
        company_id=company_id,
        hist_window=12,
        recent_window=3,
        volatility_ratio_threshold=2.0,
    )

    rows = normalize_events(
        raw,
        domain="vendor_costs",
        klass="A",
        metric_id_default="vendorcostbyvendor",
        entity_type_default="vendor",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def cost_inflation_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = cost_rules.detect_vendor_unit_cost_inflation(
        METRIC_MART,
        company_id=company_id,
        baseline_window=6,
        inflation_threshold=0.10,
        volume_change_tolerance=0.10,
        min_baseline_volume=10.0,
    )

    rows = normalize_events(
        raw,
        domain="vendor_costs",
        klass="A",
        metric_id_default="vendorunitcost",
        entity_type_default="vendor",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def new_vendor_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = cost_rules.detect_new_vendor_material_spend(
        METRIC_MART,
        company_id=company_id,
        baseline_window=6,
        dormant_threshold=6,
        min_material_threshold=5000.0,
    )

    rows = normalize_events(
        raw,
        domain="vendor_costs",
        klass="A",
        metric_id_default="vendorcostbyvendor",
        entity_type_default="vendor",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    print(f"✓ new_vendor_node: Found {len(raw)} new/reactivated vendors")
    return state


def cost_concentration_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = cost_rules.detect_vendor_concentration_shift(
        METRIC_MART,
        company_id=company_id,
        top_n=2,
        min_share_jump=0.10,
    )

    rows = normalize_events(
        raw,
        domain="vendor_costs",
        klass="A",
        metric_id_default="vendorcostbyvendor",
        entity_type_default="vendor",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def ar_customer_spike_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events: List[Dict[str, Any]] = state.get("anomaly_events", [])

    ar_events = ar_rules.detect_ar_customer_spike(
        METRIC_MART,
        company_id=company_id,
        window=6,
        min_abs=10_000.0,
        min_pct=0.30,
    )

    rows = normalize_events(
        ar_events,
        domain="ar_dso",
        klass="A",
        metric_id_default="arbalancebycustomer",
        entity_type_default="customer",
    )
    append_anomalies(rows)

    state["anomaly_events"] = events + ar_events
    return state


def dso_creep_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events: List[Dict[str, Any]] = state.get("anomaly_events", [])

    creep_events = ar_rules.detect_dso_creep_customer(
        METRIC_MART,
        company_id=company_id,
        window=6,
        min_slope=0.2,
        min_total_increase=2.0,
    )

    rows = normalize_events(
        creep_events,
        domain="ar_dso",
        klass="A",
        metric_id_default="dsobycustomer",
        entity_type_default="customer",
    )
    append_anomalies(rows)

    state["anomaly_events"] = events + creep_events
    return state


def ar_aging_structural_shift_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events: List[Dict[str, Any]] = state.get("anomaly_events", [])

    shift_events = ar_rules.detect_ar_aging_structural_shift(
        METRIC_MART,
        company_id=company_id,
        metric_key="ar_aging_60_plus_share",
        baseline_window=6,
        recent_window=3,
        min_jump_abs=0.02,
        min_jump_pct=0.20,
    )

    rows = normalize_events(
        shift_events,
        domain="ar_dso",
        klass="A",
        metric_id_default="araging60plusshare",
        entity_type_default="overall",
    )
    append_anomalies(rows)

    state["anomaly_events"] = events + shift_events
    return state


def chronic_delinquency_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events: List[Dict[str, Any]] = state.get("anomaly_events", [])

    chronic_events = ar_rules.detect_chronic_delinquency(
        METRIC_MART,
        company_id=company_id,
        window=12,
        min_high_frac=0.3,
        late_factor=1.01,
    )

    rows = normalize_events(
        chronic_events,
        domain="ar_dso",
        klass="A",
        metric_id_default="dsobycustomer",
        entity_type_default="customer",
    )
    append_anomalies(rows)

    state["anomaly_events"] = events + chronic_events
    return state


def duplicate_payment_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = pay_rules.detect_duplicate_payment(
        METRIC_MART,
        company_id=company_id,
        metric_key="paymentsimilarityindex",
        min_jump_abs=0.3,
        min_jump_pct=5.0,
    )

    rows = normalize_events(
        raw,
        domain="payments",
        klass="A",
        metric_id_default="paymentsimilarityindex",
        entity_type_default="payment",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def cash_shock_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = cash_rules.detect_cash_shock(METRIC_MART, company_id)

    rows = normalize_events(
        raw,
        domain="cash",
        klass="A",
        metric_id_default="cashbalance",
        entity_type_default="overall",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


def cash_volatility_shift_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = cash_rules.detect_cash_volatility_shift(METRIC_MART, company_id)

    rows = normalize_events(
        raw,
        domain="cash",
        klass="A",
        metric_id_default="cashbalance",
        entity_type_default="overall",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


# -------------------------------------------------------------------
# Class B payments nodes (metric mart + demo ledger)
# -------------------------------------------------------------------

def run_payments_b1_b2(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    payments_ledger = build_demo_payments_ledger(company_id)
    raw_b1 = b_pay_rules.detect_duplicate_payment_exact(
        payments_ledger,
        company_id=company_id,
        min_amount=0.0,
    )

    raw_b2 = b_pay_rules.detect_duplicate_payment_near_match(
        METRIC_MART,
        company_id=company_id,
        metric_key="paymentsimilarityindex",
        min_jump_abs=0.3,
        min_jump_pct=3.0,
        min_baseline_points=3,
    )

    raw = raw_b1 + raw_b2

    rows = normalize_events(
        raw,
        domain="payments",
        klass="B",
        metric_id_default="paymentevents",
        entity_type_default="payment",
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state


# -------------------------------------------------------------------
# Class B posting / journal nodes
# -------------------------------------------------------------------

def _build_posting_ledger_from_state(state: DetectState) -> pd.DataFrame:
    company_id = state.get("company_id", "CLOUDCO")
    je_c = state.get("journal_entries")
    if je_c is None or je_c.empty:
        print("No journal_entries in state for company, skipping posting-based B rules")
        return pd.DataFrame()

    posting_ledger = je_c.copy()
    posting_ledger["txn_type"] = "journal_entry"
    posting_ledger.rename(columns={"journal_entry_id": "transaction_id"}, inplace=True)
    for col in ["txn_date", "posting_date", "created_at"]:
        posting_ledger[col] = pd.to_datetime(posting_ledger[col])
    return posting_ledger


def backdated_posting_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    je_c = _load_tiny_journal_entries(company_id)
    if je_c.empty:
        print("B3: no tiny JEs for company, skipping")
        return state

    posting_ledger = je_c.copy()
    posting_ledger["txn_type"] = "journal_entry"
    posting_ledger.rename(columns={"journal_entry_id": "transaction_id"}, inplace=True)
    for col in ["txn_date", "posting_date", "created_at"]:
        posting_ledger[col] = pd.to_datetime(posting_ledger[col])

    print("B3 posting_ledger shape (direct):", posting_ledger.shape)

    raw = b_post.detect_backdated_posting(
        posting_ledger=posting_ledger,
        company_id=company_id,
        min_lag_days=10,
    )
    print("B3 raw count:", len(raw))

    if raw:
        rows = normalize_events(
            raw,
            domain="posting",
            klass="B",
            metric_id_default="postinglag",
            entity_type_default="transaction",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


def late_posting_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    je_c = _load_tiny_journal_entries(company_id)
    if je_c.empty:
        print("B4: no tiny JEs for company, skipping")
        return state

    posting_ledger = je_c.copy()
    posting_ledger["txn_type"] = "journal_entry"
    posting_ledger.rename(columns={"journal_entry_id": "transaction_id"}, inplace=True)
    for col in ["txn_date", "posting_date", "created_at"]:
        posting_ledger[col] = pd.to_datetime(posting_ledger[col])

    close_calendar = pd.DataFrame(
        [{"company_id": company_id, "period": "2024-01", "close_date": "2024-01-10"}]
    )

    print("B4 posting_ledger shape (direct):", posting_ledger.shape)

    raw = b_post.detect_late_posting(
        posting_ledger=posting_ledger,
        company_id=company_id,
        close_calendar=close_calendar,
        min_grace_days=0,
    )
    print("B4 raw count:", len(raw))

    if raw:
        rows = normalize_events(
            raw,
            domain="posting",
            klass="B",
            metric_id_default="lateposting",
            entity_type_default="transaction",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


def abnormal_posting_time_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    je_c = _load_tiny_journal_entries(company_id)
    if je_c.empty:
        print("B5: no tiny JEs for company, skipping")
        return state

    posting_ledger = je_c.copy()
    posting_ledger["txn_type"] = "journal_entry"
    posting_ledger.rename(columns={"journal_entry_id": "transaction_id"}, inplace=True)
    for col in ["txn_date", "posting_date", "created_at"]:
        posting_ledger[col] = pd.to_datetime(posting_ledger[col])

    print("B5 posting_ledger shape (direct):", posting_ledger.shape)

    raw = b_post.detect_abnormal_posting_time(
        posting_ledger=posting_ledger,
        company_id=company_id,
        min_total_posts_per_user=1,
        rare_fraction_threshold=1.0,
    )
    print("B5 raw count:", len(raw))

    if raw:
        rows = normalize_events(
            raw,
            domain="posting",
            klass="B",
            metric_id_default="postingtime",
            entity_type_default="user",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


def journal_entry_spike_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    je_c = _load_tiny_journal_entries(company_id)
    if je_c.empty:
        print("B6: no tiny JEs, skipping")
        return state

    je_c["posting_date"] = pd.to_datetime(je_c["posting_date"])
    je_c["period"] = je_c["posting_date"].dt.to_period("M").astype(str)

    je_counts = (
        je_c.groupby(["company_id", "period"])
        .size()
        .reset_index(name="je_count")
    )
    print("B6 je_counts:\n", je_counts)

    raw = b_journal.detect_journal_entry_spike_demo(
        je_counts=je_counts,
        company_id=company_id,
    )
    print("B6 raw count:", len(raw))

    if raw:
        rows = normalize_events(
            raw,
            domain="posting",
            klass="B",
            metric_id_default="journalentrycount",
            entity_type_default="overall",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


def excessive_reclass_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    je_c = _load_tiny_journal_entries(company_id)
    if je_c.empty:
        print("B7: no tiny JEs, skipping")
        return state

    print("B7 je rows:", len(je_c))

    raw = b_journal.detect_excessive_reclass_demo_company(
        je_df=je_c,
        company_id=company_id,
    )
    print("B7 raw count:", len(raw))

    if raw:
        rows = normalize_events(
            raw,
            domain="posting",
            klass="B",
            metric_id_default="reclasscount",
            entity_type_default="overall",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


def unusual_adjustment_freq_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    je_c = _load_tiny_journal_entries(company_id)
    if je_c.empty:
        print("B8: no tiny JEs, skipping")
        return state

    je_c["posting_date"] = pd.to_datetime(je_c["posting_date"])
    je_c["period"] = je_c["posting_date"].dt.to_period("M").astype(str)

    adj_counts = (
        je_c.groupby(["company_id", "period"])
        .size()
        .reset_index(name="adj_count")
    )
    print("B8 adj_counts:\n", adj_counts)

    raw = b_journal.detect_unusual_adjustment_freq_demo(
        adj_counts=adj_counts,
        company_id=company_id,
    )
    print("B8 raw count:", len(raw))

    if raw:
        rows = normalize_events(
            raw,
            domain="posting",
            klass="B",
            metric_id_default="adjustmentfrequency",
            entity_type_default="overall",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


def new_counterparty_material_activity_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    inv_c = _load_tiny_invoices(company_id)
    cust_events: List[Dict[str, Any]] = []
    if not inv_c.empty and {"customer_id", "invoice_date", "amount"} <= set(inv_c.columns):
        cust_events = b_counter.detect_new_counterparty_material_activity_demo(
            df=inv_c,
            company_id=company_id,
            counterparty_col="customer_id",
            date_col="invoice_date",
            amount_col="amount",
            min_material_amount=1000.0,
        )
        print("B9 customer events:", len(cust_events))
    else:
        print("B9: no usable invoices_tiny for customers")

    bills_c = _load_tiny_bills(company_id)
    vend_events: List[Dict[str, Any]] = []
    if not bills_c.empty and {"vendor_id", "bill_date", "amount"} <= set(bills_c.columns):
        vend_events = b_counter.detect_new_counterparty_material_activity_demo(
            df=bills_c,
            company_id=company_id,
            counterparty_col="vendor_id",
            date_col="bill_date",
            amount_col="amount",
            min_material_amount=1000.0,
        )
        print("B9 vendor events:", len(vend_events))
    else:
        print("B9: no usable bills_tiny for vendors")

    raw = cust_events + vend_events
    print("B9 raw count:", len(raw))

    if raw:
        rows = normalize_events(
            raw,
            domain="counterparty",
            klass="B",
            metric_id_default="counterpartyactivity",
            entity_type_default="counterparty",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


def missed_or_late_invoice_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    inv_c = _load_tiny_invoices(company_id)

    raw: List[Dict[str, Any]] = []
    required = {"customer_id", "expected_month", "invoice_date", "is_cadence_customer"}
    if not inv_c.empty and required <= set(inv_c.columns):
        inv_c = inv_c[inv_c["is_cadence_customer"] == 1].copy()
        if not inv_c.empty:
            raw = b_invoice.detect_missed_or_late_invoice_demo(
                df=inv_c,
                company_id=company_id,
                late_days_threshold=5,
            )
        print("B10 MISSED_OR_LATE_INVOICE events:", len(raw))
    else:
        print("B10: invoices_tiny missing cadence columns")

    if raw:
        rows = normalize_events(
            raw,
            domain="revenue",
            klass="B",
            metric_id_default="invoicecadence",
            entity_type_default="customer",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


def expense_wrong_account_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    gl = load_gl_entries().copy()
    gl_c = gl[gl["company_id"] == company_id].copy()

    raw: List[Dict[str, Any]] = []
    required = {"gl_entry_id", "vendor_id", "account_id", "txn_date"}
    if not gl_c.empty and required <= set(gl_c.columns):
        raw = b_expense.detect_expense_wrong_account_demo(gl_c, company_id=company_id)
        print("B11 EXPENSE_WRONG_ACCOUNT events:", len(raw))
    else:
        print("B11: no usable gl_entries_tiny")

    if raw:
        rows = normalize_events(
            raw,
            domain="posting",
            klass="B",
            metric_id_default="vendoraccountdistribution",
            entity_type_default="transaction",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


def incorrect_account_mapping_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    mapping = load_account_mapping_runs().copy()
    mapping_c = mapping[mapping["company_id"] == company_id].copy()

    raw: List[Dict[str, Any]] = []
    required = {"run_id", "source_account", "target_account"}
    if not mapping_c.empty and required <= set(mapping_c.columns):
        raw = b_mapping.detect_incorrect_account_mapping_demo(mapping_c, company_id=company_id)
        print("B12 INCORRECT_ACCOUNT_MAPPING events:", len(raw))
    else:
        print("B12: no usable account_mapping_runs_tiny")

    if raw:
        rows = normalize_events(
            raw,
            domain="posting",
            klass="B",
            metric_id_default="mappingconsistencymetrics",
            entity_type_default="account",
        )
        append_anomalies(rows)

    state["anomaly_events"] = events + raw
    return state


# -------------------------------------------------------------------
# Branch entry nodes (stubs)
# -------------------------------------------------------------------

def class_a_branch(state: DetectState) -> DetectState:
    return state


def class_b_branch(state: DetectState) -> DetectState:
    return state


# -------------------------------------------------------------------
# AR / DSO Handlers
# -------------------------------------------------------------------

def ar_customer_spike_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])

    raw = ar_rules.detect_ar_customer_spike(
        METRIC_MART,
        company_id=company_id,
        window=3,
        min_abs=100.0,
        min_pct=0.10,
    )
    rows = normalize_events(
        raw,
        domain="ar_dso",
        klass="A",
        metric_id_default="ar_balance_by_customer",
        entity_type_default="customer"
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state

def dso_creep_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])
    raw = ar_rules.detect_dso_creep_customer(
        METRIC_MART, company_id=company_id, window=6, min_slope=0.15, min_total_increase=2.0
    )
    rows = normalize_events(
        raw,
        domain="ar_dso",
        klass="A",
        metric_id_default="dso_by_customer",
        entity_type_default="customer"
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state

def ar_aging_structural_shift_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])
    raw = ar_rules.detect_ar_aging_structural_shift(METRIC_MART, company_id=company_id)
    rows = normalize_events(
        raw,
        domain="ar_dso",
        klass="A",
        metric_id_default="ar_aging_60_plus_share",
        entity_type_default="overall"
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state

def chronic_delinquency_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])
    raw = ar_rules.detect_chronic_delinquency(METRIC_MART, company_id=company_id)
    rows = normalize_events(
        raw,
        domain="ar_dso",
        klass="A",
        metric_id_default="dso_by_customer",
        entity_type_default="customer"
    )
    append_anomalies(rows)
    state["anomaly_events"] = events + raw
    return state

def demo_multi_record_spike_node(state: DetectState) -> DetectState:
    company_id = state.get("company_id", "CLOUDCO")
    events = state.get("anomaly_events", [])
    
    # Custom rule to catch the user's specific ar_balance mock dataset
    df = METRIC_MART[
        (METRIC_MART["company_id"] == company_id)
        & (METRIC_MART["metric_key"] == "ar_balance")
        & (METRIC_MART["entity_type"] == "customer")
    ].copy()
    
    raw = []
    if not df.empty and len(df) > 2:
        median_val = df["value"].median()
        for _, row in df.iterrows():
            if row["value"] > median_val * 1.5:  # 50% above median
                raw.append({
                    "rule_id": "ARCUSTOMERSPIKE",
                    "metric_domain": "ar_dso",
                    "metric_key": "ar_balance_by_customer",
                    "company_id": company_id,
                    "entity_type": "customer",
                    "entity_id": row["entity_id"],
                    "period": row["period"],
                    "baseline_value": float(median_val),
                    "current_value": float(row["value"]),
                    "variance_abs": float(row["value"] - median_val),
                    "variance_pct": float((row["value"] - median_val) / median_val * 100),
                    "severity": "high",
                })
                
    if raw:
        rows = normalize_events(
            raw,
            domain="ar_dso",
            klass="A",
            metric_id_default="ar_balance_by_customer",
            entity_type_default="customer"
        )
        append_anomalies(rows)
        state["anomaly_events"] = events + rows
        
    return state

# -------------------------------------------------------------------
# Graph builder + public runner
# -------------------------------------------------------------------

def build_detect_graph() -> StateGraph:
    builder = StateGraph(DetectState)

    builder.add_node("load_tiny_ledger", load_tiny_ledger_node)

    # Class A nodes
    builder.add_node("revenue_drop", revenue_node)
    builder.add_node("revenue_surge", revenue_surge_node)
    builder.add_node("revenue_concentration", revenue_concentration_node)
    builder.add_node("revenue_volatility", revenue_volatility_node)
    builder.add_node("revenue_churn", revenue_churn_node)

    builder.add_node("cost_spike", cost_spike_node)
    builder.add_node("cost_volatility", cost_volatility_node)
    builder.add_node("cost_inflation", cost_inflation_node)
    builder.add_node("new_vendor", new_vendor_node)
    builder.add_node("cost_concentration", cost_concentration_node)

    builder.add_node("ar_customer_spike", ar_customer_spike_node)
    builder.add_node("dso_creep", dso_creep_node)
    builder.add_node("ar_aging_structural_shift", ar_aging_structural_shift_node)
    builder.add_node("chronic_delinquency", chronic_delinquency_node)
    builder.add_node("demo_multi_record_spike", demo_multi_record_spike_node)

    builder.add_node("duplicate_payment", duplicate_payment_node)
    builder.add_node("cash_shock", cash_shock_node)
    builder.add_node("cash_vol_shift", cash_volatility_shift_node)

    # Class B nodes
    builder.add_node("run_payments_b1_b2", run_payments_b1_b2)
    builder.add_node("backdated_posting", backdated_posting_node)
    builder.add_node("late_posting", late_posting_node)
    builder.add_node("abnormal_posting_time", abnormal_posting_time_node)
    builder.add_node("journal_entry_spike", journal_entry_spike_node)
    builder.add_node("excessive_reclass", excessive_reclass_node)
    builder.add_node("unusual_adjustment_freq", unusual_adjustment_freq_node)
    builder.add_node("new_counterparty_material_activity", new_counterparty_material_activity_node)
    builder.add_node("missed_or_late_invoice", missed_or_late_invoice_node)
    builder.add_node("expense_wrong_account", expense_wrong_account_node)
    builder.add_node("incorrect_account_mapping", incorrect_account_mapping_node)
    
    # Phase 2 UI Formatting Node
    def format_anomalies_node(state: DetectState) -> DetectState:
        events = state.get("anomaly_events", [])
        if not events:
            return state
            
        llm_node = get_default_llm()
        system_prompt = '''You are an expert financial reviewer. Your job is to take an array of raw mathematical signal events and provide a UI-ready title and description for each one.
Return a JSON array of objects, strictly matching the length and order of the input array.
Each object must have two keys: "ui_title" (string) and "ui_description" (string).
Follow this style for title: "Revenue Integrity Issue - $48,900 Missing"
Follow this style for description: "• Sales Revenue: $6.8 M (17.5% below average)\\n• Office Supplies: $140,000 (300% above normal)"
Keep the descriptions concise, insightful, and formatted with bullet points if applicable. Return only the raw JSON array without markdown blocks.'''

        try:
            # Chunk limit to avoid massive context loop timeouts
            # Cap the whole pipeline to 15 events for the demo UI
            events = events[:15]
            CHUNK_SIZE = 5
            all_parsed = []
            
            for i in range(0, len(events), CHUNK_SIZE):
                chunk_events = events[i:i + CHUNK_SIZE]
                resp = llm_node.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=json.dumps(chunk_events, default=str))
                ])
                
                content = resp.content.strip()
                if content.startswith("```json"):
                    content = content.replace("```json", "", 1).rstrip("```").strip()
                elif content.startswith("```"):
                    content = content.replace("```", "", 1).rstrip("```").strip()
                    
                parsed_chunk = json.loads(content)
                if isinstance(parsed_chunk, list):
                    all_parsed.extend(parsed_chunk)
                
            for i, ev in enumerate(events):
                if i < len(all_parsed):
                    ev["ui_title"] = all_parsed[i].get("ui_title", "Unclassified Signal")
                    ev["ui_description"] = all_parsed[i].get("ui_description", "Data deviation detected.")
                    
            state["anomaly_events"] = events
        except Exception as e:
            open("demo_progress.log", "a").write(f"Failed to format signals: {e}\n")
            
        return state

    builder.add_node("format_anomalies", format_anomalies_node)

    # Linear flow: START -> loaders -> Class A -> Class B -> END
    builder.add_edge(START, "load_tiny_ledger")
    builder.add_node("load_state_memory", load_state_memory_node)
    
    builder.add_edge("load_tiny_ledger", "load_state_memory")
    builder.add_edge("load_state_memory", "revenue_drop")

    builder.add_edge("revenue_drop", "revenue_surge")
    builder.add_edge("revenue_surge", "revenue_concentration")
    builder.add_edge("revenue_concentration", "revenue_volatility")
    builder.add_edge("revenue_volatility", "revenue_churn")

    builder.add_edge("revenue_churn", "cost_spike")
    builder.add_edge("cost_spike", "cost_volatility")
    builder.add_edge("cost_volatility", "cost_inflation")
    builder.add_edge("cost_inflation", "cost_concentration")
    builder.add_edge("cost_concentration", "new_vendor")

    builder.add_edge("new_vendor", "ar_customer_spike")
    builder.add_edge("ar_customer_spike", "dso_creep")
    builder.add_edge("dso_creep", "ar_aging_structural_shift")
    builder.add_edge("ar_aging_structural_shift", "chronic_delinquency")
    builder.add_edge("chronic_delinquency", "demo_multi_record_spike")
    builder.add_edge("demo_multi_record_spike", "duplicate_payment")

    builder.add_edge("duplicate_payment", "cash_shock")
    builder.add_edge("cash_shock", "cash_vol_shift")

    builder.add_edge("cash_vol_shift", "run_payments_b1_b2")
    builder.add_edge("run_payments_b1_b2", "backdated_posting")
    builder.add_edge("backdated_posting", "late_posting")
    builder.add_edge("late_posting", "abnormal_posting_time")
    builder.add_edge("abnormal_posting_time", "journal_entry_spike")
    builder.add_edge("journal_entry_spike", "excessive_reclass")
    builder.add_edge("excessive_reclass", "unusual_adjustment_freq")
    builder.add_edge("unusual_adjustment_freq", "new_counterparty_material_activity")
    builder.add_edge("new_counterparty_material_activity", "missed_or_late_invoice")
    builder.add_edge("missed_or_late_invoice", "expense_wrong_account")
    builder.add_edge("expense_wrong_account", "incorrect_account_mapping")
    builder.add_edge("incorrect_account_mapping", "format_anomalies")
    builder.add_edge("format_anomalies", END)

    return builder.compile()


detect_graph = build_detect_graph()


def run_detect_agent(company_id: str = "CLOUDCO") -> DetectState:
    open("demo_progress.log", "a").write(f"In run_detect_agent for {company_id}\n")
    init = {"company_id": company_id, "anomaly_events": [], "state_memory_events": []}
    try:
        open("demo_progress.log", "a").write(f"Invoking DETECT_GRAPH via stream for {company_id}...\n")
        final_state = dict(init)
        for event in detect_graph.stream(init, config={"recursion_limit": 150}):
            step_name = list(event.keys())[0] if isinstance(event, dict) else "unknown"
            open("demo_progress.log", "a").write(f"Finished node: {step_name}\n")
            step_state = event[step_name]
            
            # Aggregate anomaly events safely (stream yields partial diffs!)
            if "anomaly_events" in step_state:
                # Update final state arrays to ensure we preserve accumulated items
                final_state["anomaly_events"] = step_state["anomaly_events"]
                
        open("demo_progress.log", "a").write(f"Completed DETECT_GRAPH for {company_id} with {len(final_state.get('anomaly_events', []))} events.\n")
        return final_state
    except Exception as e:
        open("demo_progress.log", "a").write(f"DETECT_GRAPH CAUGHT EXCEPTION: {e}\n")
        return init
