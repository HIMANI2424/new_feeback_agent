# app/src/tools/explain_tools/evidence_loaders.py

import pandas as pd
from typing import Dict, Any

from app.src.tools.metrics import METRIC_MART
from app.src.tools.data_loader import (
    load_invoices,
    load_bills,
    load_vendors,
    load_payments,
    load_journal_entries,
    load_account_mapping_runs,
)


# =====================================================
# Revenue loaders
# =====================================================

def _invoices_with_period() -> pd.DataFrame:
    df = load_invoices().copy()
    if "period" not in df.columns:
        df["period"] = pd.to_datetime(df["invoice_date"]).dt.strftime("%Y-%m")
    return df


def load_revenue_txns_for_event(event: Dict[str, Any]) -> pd.DataFrame:
    company_id = event["company_id"]
    period = event["period"]          # "2024-01"
    customer_id = event["entity_id"]  # e.g. "ACME"

    df = _invoices_with_period()
    mask = (
        (df["company_id"] == company_id)
        & (df["period"] == period)
        & (df["customer_id"] == customer_id)
    )
    return df.loc[mask].copy()


def load_rev_customer_surge_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _invoices_with_period()
    return df[
        (df["company_id"] == event["company_id"])
        & (df["customer_id"] == event["entity_id"])
        & (df["period"] == event["period"])
    ].copy()


def load_rev_concentration_shift_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _invoices_with_period()
    return df[
        (df["company_id"] == event["company_id"])
        & (df["period"] == event["period"])
    ].copy()


def load_rev_volatility_regime_shift_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _invoices_with_period()
    return df[df["company_id"] == event["company_id"]].copy()


def load_customer_churn_behavior_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _invoices_with_period()
    return df[
        (df["company_id"] == event["company_id"])
        & (df["customer_id"] == event["entity_id"])
    ].copy()


# =====================================================
# Vendor / AP loaders
# =====================================================

def _bills_with_period() -> pd.DataFrame:
    df = load_bills().copy()
    if "period" not in df.columns and "bill_date" in df.columns:
        df["period"] = pd.to_datetime(df["bill_date"]).dt.strftime("%Y-%m")
    for col in ["quantity", "unit_price"]:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def load_vendor_txns_for_event(event: Dict[str, Any]) -> pd.DataFrame:
    df = _bills_with_period()
    mask = (
        (df["company_id"] == event["company_id"])
        & (df["vendor_id"] == event["entity_id"])
        & (df["period"] == event["period"])
    )
    return df.loc[mask].copy()


def load_vendor_cost_volatility_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _bills_with_period()
    mask = (
        (df["company_id"] == event["company_id"])
        & (df["vendor_id"] == event["entity_id"])
    )
    return df.loc[mask].copy()


def load_vendor_unit_cost_inflation_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = load_bills().copy()
    mask = (
        (df["company_id"] == event["company_id"])
        & (df["vendor_id"] == event["entity_id"])
    )
    txns = df.loc[mask].copy()

    for col in ["amount", "quantity", "unit_price"]:
        if col in txns.columns:
            txns[col] = pd.to_numeric(txns[col], errors="coerce")

    if "period" not in txns.columns and "bill_date" in txns.columns:
        txns["bill_date"] = pd.to_datetime(txns["bill_date"])
        txns["period"] = txns["bill_date"].dt.to_period("M").astype(str)

    return txns


def load_new_vendor_material_spend_txns(ev: Dict[str, Any]) -> pd.DataFrame:
    bills = load_bills().copy()
    vendors = load_vendors().copy()

    company_id = ev["company_id"]
    vendor_key = ev["entity_id"]           # 'NEWV' or 'OLDHELP'

    vm = vendors[
        (vendors["company_id"] == company_id)
        & (vendors["vendor_key"] == vendor_key)
    ]
    if vm.empty:
        return bills.iloc[0:0].copy()

    vendor_id = vm["vendor_id"].iloc[0]

    vend_bills = bills[
        (bills["company_id"] == company_id)
        & (bills["vendor_id"] == vendor_id)
    ].copy()
    if vend_bills.empty:
        return vend_bills

    vend_bills["bill_month"] = pd.to_datetime(vend_bills["bill_date"]).dt.to_period("M")
    first_month = vend_bills["bill_month"].min()

    first_month_bills = vend_bills[vend_bills["bill_month"] == first_month].copy()

    first_month_bills = first_month_bills.merge(
        vm[["company_id", "vendor_id", "created_at", "status"]],
        on=["company_id", "vendor_id"],
        how="left",
    )

    return first_month_bills


def load_vendor_concentration_shift_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _bills_with_period()
    mask = (
        (df["company_id"] == event["company_id"])
        & (df["period"] == event["period"])
    )
    return df.loc[mask].copy()


# =====================================================
# AR / DSO context loaders
# =====================================================

def load_ar_customer_spike_ctx(event: Dict[str, Any]) -> pd.DataFrame:
    df = METRIC_MART[
        (METRIC_MART["company_id"] == event["company_id"])
        & (METRIC_MART["metric_key"] == "ar_balance_by_customer")
        & (METRIC_MART["entity_id"] == event["entity_id"])
    ].copy()
    if df.empty:
        return df
    df["period_date"] = pd.to_datetime(df["period_date"])
    return df.sort_values("period_date")


def load_dso_creep_ctx(event: Dict[str, Any]) -> pd.DataFrame:
    df = METRIC_MART[
        (METRIC_MART["company_id"] == event["company_id"])
        & (METRIC_MART["metric_key"] == "dso_by_customer")
        & (METRIC_MART["entity_id"] == event["entity_id"])
    ].copy()
    if df.empty:
        return df
    df["period_date"] = pd.to_datetime(df["period_date"])
    return df.sort_values("period_date")


def load_ar_aging_shift_ctx(event: Dict[str, Any]) -> pd.DataFrame:
    df = METRIC_MART[
        (METRIC_MART["company_id"] == event["company_id"])
        & (METRIC_MART["metric_key"] == "ar_aging_60_plus_share")
    ].copy()
    if df.empty:
        return df
    df["period_date"] = pd.to_datetime(df["period_date"])
    return df.sort_values("period_date")


def load_chronic_delinquency_ctx(event: Dict[str, Any]) -> pd.DataFrame:
    df = METRIC_MART[
        (METRIC_MART["company_id"] == event["company_id"])
        & (METRIC_MART["metric_key"] == "dso_by_customer")
        & (METRIC_MART["entity_id"] == event["entity_id"])
    ].copy()
    if df.empty:
        return df
    df["period_date"] = pd.to_datetime(df["period_date"])
    return df.sort_values("period_date")


# =====================================================
# Cash context loaders
# =====================================================

def load_cash_balance_ctx(event: Dict[str, Any]) -> pd.DataFrame:
    company_id = event["company_id"]

    df = METRIC_MART[
        (METRIC_MART["company_id"] == company_id)
        & (METRIC_MART["metric_key"] == "cash_balance")
        & (METRIC_MART["entity_type"] == "overall")
    ].copy()

    if df.empty:
        return df

    df["period_date"] = pd.to_datetime(df["period_date"])
    return df.sort_values("period_date")


# =====================================================
# Payments loaders (B1–B2)
# =====================================================

def _payments_with_date() -> pd.DataFrame:
    df = load_payments().copy()
    if "payment_date" not in df.columns:
        df["payment_date"] = pd.to_datetime(df["txn_date"])
    return df


def load_duplicate_payment_exact_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _payments_with_date()
    vendor_id = event["entity_id"]
    if "amount" not in event or "txn_date" not in event:
        return df.iloc[0:0] 
    amount = float(event["amount"])
    anchor_date = pd.to_datetime(event["txn_date"])

    mask = (
        (df["company_id"] == event["company_id"])
        & (df["vendor_id"] == vendor_id)
        & (df["amount"] == amount)
        & (df["payment_date"].between(
            anchor_date - pd.Timedelta(days=1),
            anchor_date + pd.Timedelta(days=1),
        ))
    )
    return df.loc[mask].copy()


def load_duplicate_payment_near_match_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _payments_with_date()
    vendor_id = event["entity_id"]
    anchor_date = pd.to_datetime(event["txn_date"])
    anchor_amount = float(event["amount"])

    lower = anchor_amount * 0.99
    upper = anchor_amount * 1.01

    mask = (
        (df["company_id"] == event["company_id"])
        & (df["vendor_id"] == vendor_id)
        & (df["payment_date"].between(
            anchor_date - pd.Timedelta(days=3),
            anchor_date + pd.Timedelta(days=3),
        ))
        & (df["amount"].between(lower, upper))
    )
    return df.loc[mask].copy()


# =====================================================
# Journal loaders (B3–B9, B10 helper)
# =====================================================

def _journals_with_period() -> pd.DataFrame:
    df = load_journal_entries().copy()
    df["txn_date"] = pd.to_datetime(df["txn_date"])
    df["posting_date"] = pd.to_datetime(df["posting_date"])
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["posting_ts"] = df["created_at"]
    if "period" not in df.columns:
        df["period"] = df["posting_date"].dt.to_period("M").astype(str)
    return df


def load_backdated_posting_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _journals_with_period()
    company_id = event["company_id"]
    period = event["period"]
    threshold = int(event.get("lag_threshold_days", 7))

    df = df[
        (df["company_id"] == company_id)
        & (df["period"] == period)
    ].copy()

    df["lag_days"] = (df["posting_date"] - df["txn_date"]).dt.days
    return df[df["lag_days"] > threshold].copy()


def load_late_posting_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _journals_with_period()
    company_id = event["company_id"]
    period = event["period"]

    return df[
        (df["company_id"] == company_id)
        & (df["period"] == period)
    ].copy()


def load_abnormal_posting_time_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _journals_with_period()
    company_id = event["company_id"]
    period = event["period"]

    df = df[
        (df["company_id"] == company_id)
        & (df["period"] == period)
    ].copy()

    hours = df["posting_ts"].dt.hour
    off_hours_mask = (hours >= 20) | (hours < 6)
    return df[off_hours_mask].copy()


def load_journal_entry_spike_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _journals_with_period()
    company_id = event["company_id"]
    period = event["period"]
    return df[
        (df["company_id"] == company_id)
        & (df["period"] == period)
    ].copy()


def load_excessive_reclass_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _journals_with_period()
    anomaly_month = str(pd.Period(event["period"], freq="M"))
    mask = (
        (df["company_id"] == event["company_id"])
        & (df["entry_type"] == "reclass")
        & (df["period"] == anomaly_month)
    )
    return df.loc[mask].copy()


def load_unusual_adjustment_freq_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _journals_with_period()
    period_month = str(pd.Period(event["period"], freq="M"))
    mask = (
        (df["company_id"] == event["company_id"])
        & (df["period"] == period_month)
        & (df["entry_type"] != "standard")
    )
    return df.loc[mask].copy()


def load_new_counterparty_material_activity_txns(event: Dict[str, Any]) -> pd.DataFrame:
    df = _journals_with_period()
    period_month = str(pd.Period(event["period"], freq="M"))
    mask = (
        (df["company_id"] == event["company_id"])
        & (df["period"] == period_month)
    )
    return df.loc[mask].copy()


def load_missed_or_late_invoice_txns(ev: Dict[str, Any]) -> pd.DataFrame:
    company_id = ev["company_id"]
    period = str(ev["period"])
    customer_key = ev["entity_id"]

    je = _journals_with_period()
    month = str(pd.Period(period, freq="M"))

    mask = (
        (je["company_id"] == company_id)
        & (je["period"] == month)
    )

    if "customer_id" in je.columns:
        mask &= (je["customer_id"] == customer_key)

    return je.loc[mask].copy()


# =====================================================
# B11 – EXPENSE_WRONG_ACCOUNT
# =====================================================

def load_expense_wrong_account_txns(ev: Dict[str, Any]) -> pd.DataFrame:
    bills = load_bills().copy()
    vendors = load_vendors().copy()
    gl = _journals_with_period()

    company_id = ev["company_id"]
    gl_id = ev["entity_id"]                  # e.g. 'JE-002'

    je = gl[
        (gl["company_id"] == company_id)
        & (gl["journal_entry_id"] == gl_id)
    ]
    if je.empty or "vendor_id" not in je.columns:
        return bills.iloc[0:0].copy()

    vendor_id = je["vendor_id"].iloc[0]

    hist = bills[
        (bills["company_id"] == company_id)
        & (bills["vendor_id"] == vendor_id)
    ].copy()
    if hist.empty:
        return hist

    latest_date = hist["bill_date"].max()
    hist["is_current_txn"] = hist["bill_date"] == latest_date

    hist = hist.merge(
        vendors[["company_id", "vendor_id", "created_at", "status"]],
        on=["company_id", "vendor_id"],
        how="left",
    )

    return hist


# =====================================================
# B12 – INCORRECT_ACCOUNT_MAPPING
# =====================================================

def load_incorrect_account_mapping_txns(ev: Dict[str, Any]) -> pd.DataFrame:
    company_id = ev["company_id"]
    account_key = ev["entity_id"]          # e.g. '7000-Marketing'

    amap = load_account_mapping_runs().copy()

    rows = amap[
        (amap["company_id"] == company_id)
        & (amap["source_account"] == account_key)
    ].copy()

    if "run_id" in rows.columns:
        rows = rows.sort_values("run_id")

    return rows
