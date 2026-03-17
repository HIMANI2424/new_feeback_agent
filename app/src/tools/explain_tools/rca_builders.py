# app/src/tools/explain_tools/rca_builders.py

import pandas as pd
from typing import Dict, Any, List


# ---------- Revenue: customer drop ----------

def build_rca_for_rev_customer_drop(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    REVCUSTOMERDROP:
    Attribute the revenue change to individual invoices for this customer & period.
    """
    delta_abs = event["variance_abs"]
    if txns is None or txns.empty:
        return []

    grp = (
        txns.groupby("invoice_id", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
    )

    rows: List[Dict[str, Any]] = []
    total = abs(delta_abs) if delta_abs != 0 else float(grp["amount"].sum())

    for rank, row in enumerate(grp.itertuples(index=False), start=1):
        contribution_abs = float(row.amount)
        contribution_pct = float(contribution_abs / total) if total else 0.0

        summary = (
            f"Invoice {row.invoice_id} contributed {contribution_abs:,.0f} "
            f"({contribution_pct:.0%}) of the revenue change."
        )

        rows.append(
            {
                "anomaly_id": event["event_key"],
                "company_id": event["company_id"],
                "rule_id": event["rule_id"],
                "hypothesis_rank": rank,
                "driver_dimension": "invoice",
                "driver_key": row.invoice_id,
                "txn_count": int((txns["invoice_id"] == row.invoice_id).sum()),
                "contribution_abs": contribution_abs,
                "contribution_pct": contribution_pct,
                "evidence_refs": {
                    "table": "invoices_tiny",
                    "invoice_ids": [row.invoice_id],
                },
                "summary": summary,
                "confidence": 0.9,
            }
        )

    return rows


# ---------- Revenue: customer surge ----------

def build_rca_for_rev_customer_surge(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    REVCUSTOMERSURGE:
    Attribute a revenue surge to the largest invoices in that customer-period.
    """
    if txns is None or txns.empty:
        return []

    txns_sorted = txns.sort_values("amount", ascending=False)
    total = float(txns_sorted["amount"].sum()) or 1.0

    rows: List[Dict[str, Any]] = []
    for rank, row in enumerate(txns_sorted.itertuples(index=False), start=1):
        contribution_abs = float(row.amount)
        contribution_pct = float(contribution_abs / total)

        summary = (
            f"Invoice {row.invoice_id} contributed {contribution_abs:,.0f} "
            f"({contribution_pct:.0%}) of the surge revenue for customer {row.customer_id}."
        )

        rows.append(
            {
                "anomaly_id": event["event_key"],
                "company_id": event["company_id"],
                "rule_id": event["rule_id"],
                "hypothesis_rank": rank,
                "driver_dimension": "invoice",
                "driver_key": row.invoice_id,
                "txn_count": int((txns["invoice_id"] == row.invoice_id).sum()),
                "contribution_abs": contribution_abs,
                "contribution_pct": contribution_pct,
                "evidence_refs": {
                    "table": "invoices_tiny",
                    "invoice_ids": [row.invoice_id],
                },
                "summary": summary,
                "confidence": 0.9,
            }
        )

    return rows


# ---------- Revenue: concentration shift ----------

def build_rca_for_rev_concentration_shift(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    REVCONCENTRATIONSHIFT:
    Attribute a concentration shift to customers with highest period revenue share.
    """
    if txns is None or txns.empty:
        return []

    grp = (
        txns.groupby("customer_id", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
    )
    total = float(grp["amount"].sum()) or 1.0

    rows: List[Dict[str, Any]] = []
    for rank, row in enumerate(grp.itertuples(index=False), start=1):
        contribution_abs = float(row.amount)
        contribution_pct = float(contribution_abs / total)

        summary = (
            f"Customer {row.customer_id} contributed {contribution_abs:,.0f} "
            f"({contribution_pct:.0%}) of period revenue, increasing concentration in top customers."
        )

        rows.append(
            {
                "anomaly_id": event["event_key"],
                "company_id": event["company_id"],
                "rule_id": event["rule_id"],
                "hypothesis_rank": rank,
                "driver_dimension": "customer",
                "driver_key": row.customer_id,
                "txn_count": int((txns["customer_id"] == row.customer_id).sum()),
                "contribution_abs": contribution_abs,
                "contribution_pct": contribution_pct,
                "evidence_refs": {
                    "table": "invoices_tiny",
                    "customer_ids": [row.customer_id],
                },
                "summary": summary,
                "confidence": 0.9,
            }
        )

    return rows


# ---------- Revenue: volatility regime shift ----------

def build_rca_for_rev_volatility_regime_shift(
    event: Dict[str, Any],
    txns: pd.DataFrame,
    recent_periods: int = 3,
    baseline_periods: int = 6,
) -> List[Dict[str, Any]]:
    """
    REVVOLATILITYREGIMESHIFT:
    Highlight recent periods whose revenue deviates most from baseline mean.
    """
    if txns is None or txns.empty:
        return []

    per_period = (
        txns.groupby("period", as_index=False)["amount"]
        .sum()
        .sort_values("period")
    )

    if len(per_period) < recent_periods + baseline_periods:
        baseline = per_period.iloc[:-recent_periods].copy()
        recent = per_period.iloc[-recent_periods:].copy()
    else:
        baseline = per_period.iloc[-(recent_periods + baseline_periods):-recent_periods].copy()
        recent = per_period.iloc[-recent_periods:].copy()

    baseline_mean = float(baseline["amount"].mean() or 0.0)
    baseline_std = float(baseline["amount"].std(ddof=0) or 1.0)

    rows: List[Dict[str, Any]] = []
    for rank, row in enumerate(recent.itertuples(index=False), start=1):
        deviation = float(row.amount - baseline_mean)
        z_score = float(deviation / baseline_std) if baseline_std else 0.0

        summary = (
            f"Period {row.period} revenue {row.amount:,.0f} deviates from the "
            f"baseline mean {baseline_mean:,.0f} by {deviation:,.0f} "
            f"(~{z_score:.1f} standard deviations), contributing to the high-volatility regime."
        )

        rows.append(
            {
                "anomaly_id": event["event_key"],
                "company_id": event["company_id"],
                "rule_id": event["rule_id"],
                "hypothesis_rank": rank,
                "driver_dimension": "period",
                "driver_key": row.period,
                "txn_count": int((txns["period"] == row.period).sum()),
                "contribution_abs": deviation,
                "contribution_pct": 0.0,
                "evidence_refs": {
                    "table": "invoices_tiny",
                    "periods": [row.period],
                },
                "summary": summary,
                "confidence": 0.85,
            }
        )

    return rows


# ---------- Revenue: customer churn behavior ----------

def build_rca_for_customer_churn_behavior(
    event: Dict[str, Any],
    txns: pd.DataFrame,
    lookback_periods: int = 4,
) -> List[Dict[str, Any]]:
    """
    CUSTOMERCHURNBEHAVIOR:
    Compare current period revenue vs trailing average for this customer.
    """
    if txns is None or txns.empty:
        return []

    customer_id = event["entity_id"]
    target_period = event["period"]

    per_period = (
        txns.groupby("period", as_index=False)["amount"]
        .sum()
        .sort_values("period")
    )

    if target_period not in set(per_period["period"]):
        return []

    curr_row = per_period[per_period["period"] == target_period].iloc[0]
    curr_rev = float(curr_row["amount"])

    trailing = per_period[per_period["period"] < target_period].tail(lookback_periods)
    if trailing.empty:
        return []

    trailing_mean = float(trailing["amount"].mean() or 0.0)
    delta = float(curr_rev - trailing_mean)

    summary = (
        f"Customer {customer_id} revenue in {target_period} is {curr_rev:,.0f} "
        f"vs a trailing average of {trailing_mean:,.0f} over the last {len(trailing)} periods, "
        "indicating near-zero activity consistent with churn."
    )

    row_out = {
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "customer",
        "driver_key": customer_id,
        "txn_count": int((txns["period"] == target_period).sum()),
        "contribution_abs": delta,
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "invoices_tiny",
            "customer_ids": [customer_id],
            "periods": [target_period] + trailing["period"].tolist(),
        },
        "summary": summary,
        "confidence": 0.9,
    }

    return [row_out]


# ---------- Vendor cost ----------

def build_rca_for_vendor_cost(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    VENDOR_COST_SPIKE:
    Attribute vendor cost change to individual bills.
    """
    if txns is None or txns.empty:
        return []

    delta_abs = event["variance_abs"]

    grp = (
        txns.groupby("bill_id", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
    )

    total = abs(delta_abs) if delta_abs != 0 else float(grp["amount"].sum())
    rows: List[Dict[str, Any]] = []

    for rank, row in enumerate(grp.itertuples(index=False), start=1):
        contribution_abs = float(row.amount)
        contribution_pct = float(contribution_abs / total) if total else 0.0

        summary = (
            f"Bill {row.bill_id} contributed {contribution_abs:,.0f} "
            f"({contribution_pct:.0%}) of the vendor cost change."
        )

        rows.append(
            {
                "anomaly_id": event["event_key"],
                "company_id": event["company_id"],
                "rule_id": event["rule_id"],
                "hypothesis_rank": rank,
                "driver_dimension": "bill",
                "driver_key": row.bill_id,
                "txn_count": int((txns["bill_id"] == row.bill_id).sum()),
                "contribution_abs": contribution_abs,
                "contribution_pct": contribution_pct,
                "evidence_refs": {
                    "table": "bills_tiny",
                    "bill_ids": [row.bill_id],
                },
                "summary": summary,
                "confidence": 0.9,
            }
        )

    return rows


def build_rca_for_vendor_cost_volatility_shift(
    event: Dict[str, Any],
    txns: pd.DataFrame,
    recent_periods: int = 3,
    baseline_periods: int = 6,
) -> List[Dict[str, Any]]:
    """
    VENDOR_COST_VOLATILITY_SHIFT:
    Attribute volatility shift to recent periods whose spend deviates most from baseline.
    """
    if txns is None or txns.empty:
        return []

    per_period = (
        txns.groupby("period", as_index=False)["amount"]
        .sum()
        .sort_values("period")
    )

    if len(per_period) < recent_periods + baseline_periods:
        baseline = per_period.iloc[:-recent_periods].copy()
        recent = per_period.iloc[-recent_periods:].copy()
    else:
        baseline = per_period.iloc[-(recent_periods + baseline_periods):-recent_periods].copy()
        recent = per_period.iloc[-recent_periods:].copy()

    baseline_mean = float(baseline["amount"].mean() or 0.0)
    baseline_std = float(baseline["amount"].std(ddof=0) or 1.0)

    rows: List[Dict[str, Any]] = []
    for rank, row in enumerate(recent.itertuples(index=False), start=1):
        deviation = float(row.amount - baseline_mean)
        z_score = float(deviation / baseline_std) if baseline_std else 0.0

        summary = (
            f"Vendor {event['entity_id']} spend in {row.period} is {row.amount:,.0f}, "
            f"{deviation:+,.0f} vs baseline mean {baseline_mean:,.0f} "
            f"(~{z_score:.1f} standard deviations), contributing to the high-volatility regime."
        )

        rows.append(
            {
                "anomaly_id": event["event_key"],
                "company_id": event["company_id"],
                "rule_id": event["rule_id"],
                "hypothesis_rank": rank,
                "driver_dimension": "period",
                "driver_key": row.period,
                "txn_count": int((txns["period"] == row.period).sum()),
                "contribution_abs": deviation,
                "contribution_pct": 0.0,
                "evidence_refs": {
                    "table": "bills_tiny",
                    "periods": [row.period],
                    "vendor_ids": [event["entity_id"]],
                },
                "summary": summary,
                "confidence": 0.85,
            }
        )

    return rows


def build_rca_for_vendor_unit_cost_inflation(
    event: Dict[str, Any],
    txns: pd.DataFrame,
    baseline_periods: int = 3,
    recent_periods: int = 3,
) -> List[Dict[str, Any]]:
    """
    VENDOR_UNIT_COST_INFLATION:
    Explain unit cost inflation by comparing recent vs baseline unit prices.
    """
    if txns is None or txns.empty:
        return []

    if "unit_price" not in txns.columns or "quantity" not in txns.columns:
        return []

    per_period = (
        txns.groupby("period", as_index=False)
        .agg(
            total_amount=("amount", "sum"),
            total_qty=("quantity", "sum"),
            avg_unit_price=("unit_price", "mean"),
        )
        .sort_values("period")
    )

    if len(per_period) < baseline_periods + recent_periods:
        baseline = per_period.iloc[:-recent_periods].copy()
        recent = per_period.iloc[-recent_periods:].copy()
    else:
        baseline = per_period.iloc[-(baseline_periods + recent_periods):-recent_periods].copy()
        recent = per_period.iloc[-recent_periods:].copy()

    baseline_price = float(baseline["avg_unit_price"].mean() or 0.0)

    rows: List[Dict[str, Any]] = []
    for rank, row in enumerate(recent.itertuples(index=False), start=1):
        price_increase = float(row.avg_unit_price - baseline_price)
        summary = (
            f"Average unit price in {row.period} is {row.avg_unit_price:,.2f} "
            f"vs baseline {baseline_price:,.2f} (change {price_increase:+.2f}), "
            f"with quantity {row.total_qty:,.0f} roughly stable."
        )

        rows.append(
            {
                "anomaly_id": event["event_key"],
                "company_id": event["company_id"],
                "rule_id": event["rule_id"],
                "hypothesis_rank": rank,
                "driver_dimension": "period",
                "driver_key": row.period,
                "txn_count": int((txns["period"] == row.period).sum()),
                "contribution_abs": price_increase,
                "contribution_pct": 0.0,
                "evidence_refs": {
                    "table": "bills_tiny",
                    "periods": [row.period],
                    "vendor_ids": [event["entity_id"]],
                },
                "summary": summary,
                "confidence": 0.9,
            }
        )

    return rows


# ---------- New vendor material spend ----------

def build_rca_for_new_vendor_material_spend(
    ev: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    Explain B8: new vendor appears with large spend.
    """
    if txns is None or txns.empty:
        return []

    vendor_id = txns["vendor_id"].iloc[0]
    company_id = ev["company_id"]

    first_month = txns["bill_month"].iloc[0]
    total_amt = float(txns["amount"].sum())
    n_bills = int(len(txns))

    vendor_status = txns.get("status", pd.Series(["unknown"])).iloc[0]
    created_at = txns.get("created_at", pd.Series([None])).iloc[0]

    summary = (
        f"Vendor {vendor_id} is effectively new for {company_id}; its first spend "
        f"month {first_month} already shows {n_bills} bill(s) totaling {total_amt:,.0f}. "
        "This abrupt, material onboarding of a new vendor may indicate control or "
        "scope creep and warrants review of vendor setup and approvals."
    )

    return [{
        "anomaly_id": ev["event_key"],
        "company_id": company_id,
        "rule_id": ev["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "vendor",
        "driver_key": vendor_id,
        "txn_count": n_bills,
        "contribution_abs": total_amt,
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "bills_tiny",
            "vendor_id": vendor_id,
            "bill_month": str(first_month),
        },
        "summary": summary,
        "confidence": 0.9,
    }]


def build_rca_for_vendor_concentration_shift(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    VENDOR_CONCENTRATIONSHIFT:
    Explain vendor concentration shift by attributing spend to top vendors.
    """
    if txns is None or txns.empty:
        return []

    grp = (
        txns.groupby("vendor_id", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
    )

    total = float(grp["amount"].sum()) or 1.0
    rows: List[Dict[str, Any]] = []

    for rank, row in enumerate(grp.itertuples(index=False), start=1):
        contribution_abs = float(row.amount)
        contribution_pct = float(contribution_abs / total)

        summary = (
            f"Vendor {row.vendor_id} received {contribution_abs:,.0f} "
            f"({contribution_pct:.0%}) of period spend, increasing concentration in top vendors."
        )

        rows.append(
            {
                "anomaly_id": event["event_key"],
                "company_id": event["company_id"],
                "rule_id": event["rule_id"],
                "hypothesis_rank": rank,
                "driver_dimension": "vendor",
                "driver_key": row.vendor_id,
                "txn_count": int((txns["vendor_id"] == row.vendor_id).sum()),
                "contribution_abs": contribution_abs,
                "contribution_pct": contribution_pct,
                "evidence_refs": {
                    "table": "bills_tiny",
                    "vendor_ids": [row.vendor_id],
                },
                "summary": summary,
                "confidence": 0.9,
            }
        )

    return rows


# ---------- AR / DSO RCA ----------

def build_rca_for_ar_customer_spike(event: dict, ctx: pd.DataFrame) -> list[dict]:
    if ctx is None or ctx.empty:
        return []
    ctx = ctx.sort_values("period_date")
    current = ctx.iloc[-1]
    baseline_slice = ctx.iloc[:-1].tail(6)
    baseline = float(baseline_slice["value"].mean()) if not baseline_slice.empty else float(event.get("baseline_value", 0.0))
    delta = float(current["value"] - baseline)
    summary = (
        f"Customer {event['entity_id']} AR in {event['period']} is "
        f"{float(current['value']):,.0f} vs baseline {baseline:,.0f}, "
        f"an increase of {delta:,.0f}."
    )
    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "customer",
        "driver_key": event["entity_id"],
        "contribution_abs": delta,
        "contribution_pct": 1.0,
        "context_periods": [
            {"period": str(r["period"]), "value": float(r["value"])}
            for _, r in ctx.tail(7).iterrows()
        ],
        "summary": summary,
        "confidence": 0.9,
    }]


def build_rca_for_dso_creep(event: dict, ctx: pd.DataFrame) -> list[dict]:
    if ctx is None or ctx.empty:
        return []
    ctx = ctx.sort_values("period_date")
    window = min(len(ctx), 12)
    w = ctx.tail(window).copy()
    vals = w["value"].astype(float)
    y0, y1 = float(vals.iloc[0]), float(vals.iloc[-1])
    total_inc = y1 - y0
    slope = total_inc / (window - 1) if window > 1 else 0.0
    baseline = y0
    late_threshold = baseline * 1.15
    late_frac = float((vals > late_threshold).mean())
    summary = (
        f"Customer {event['entity_id']} DSO increased from {baseline:.1f} to {y1:.1f} days "
        f"over {window} months (slope {slope:.2f} days/month; "
        f"{late_frac:.0%} of months above {late_threshold:.1f} days)."
    )
    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "customer",
        "driver_key": event["entity_id"],
        "contribution_abs": total_inc,
        "contribution_pct": 1.0,
        "context_periods": [
            {"period": str(r["period"]), "value": float(r["value"])}
            for _, r in w.iterrows()
        ],
        "summary": summary,
        "confidence": 0.9,
    }]


def build_rca_for_ar_aging_structural_shift(event: dict, ctx: pd.DataFrame) -> list[dict]:
    if ctx is None or ctx.empty:
        return []
    ctx = ctx.sort_values("period_date")
    baseline_window, recent_window = 6, 3
    if len(ctx) < baseline_window + recent_window:
        return []
    baseline = ctx.iloc[:baseline_window]["value"].mean()
    recent = ctx.iloc[-recent_window:]["value"].mean()
    jump_abs = recent - baseline
    jump_pct = (jump_abs / baseline) if baseline > 0 else 0.0
    summary = (
        f"60+ AR share increased from {baseline:.1%} to {recent:.1%}, "
        f"a jump of {jump_abs:.1%} ({jump_pct:.0%} relative)."
    )
    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "company",
        "driver_key": event["company_id"],
        "contribution_abs": float(jump_abs),
        "contribution_pct": 1.0,
        "context_periods": [
            {"period": str(r["period"]), "value": float(r["value"])}
            for _, r in ctx.tail(12).iterrows()
        ],
        "summary": summary,
        "confidence": 0.9,
    }]


def build_rca_for_chronic_delinquency(event: dict, ctx: pd.DataFrame) -> list[dict]:
    if ctx is None or ctx.empty:
        return []
    ctx = ctx.sort_values("period_date")
    window = min(len(ctx), 12)
    w = ctx.tail(window).copy()
    vals = w["value"].astype(float)
    baseline = float(vals.median())
    late_threshold = baseline * 1.15
    late_mask = vals > late_threshold
    late_frac = float(late_mask.mean())
    summary = (
        f"Customer {event['entity_id']} shows chronic delinquency: "
        f"median DSO {baseline:.1f} days, {late_frac:.0%} of last {window} "
        f"months above {late_threshold:.1f} days."
    )
    periods_detail = []
    for (_, r), is_late in zip(w.iterrows(), late_mask):
        periods_detail.append(
            {
                "period": str(r["period"]),
                "value": float(r["value"]),
                "is_late": bool(is_late),
            }
        )
    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "customer",
        "driver_key": event["entity_id"],
        "contribution_abs": float(event.get("variance_abs", vals.iloc[-1] - baseline)),
        "contribution_pct": 1.0,
        "late_fraction": late_frac,
        "context_periods": periods_detail,
        "summary": summary,
        "confidence": 0.9,
    }]


# ---------- Cash ----------

def build_rca_for_cash_shock(event: dict, ctx: pd.DataFrame) -> list[dict]:
    """
    CASH_SHOCK:
    One big cash drop vs recent baseline.
    ctx: METRIC_MART slice for cashbalance (company, overall) with period + value.
    """
    if ctx is None or ctx.empty:
        return []

    ctx = ctx.sort_values("period_date")
    shock_period = event["period"]
    if shock_period not in set(ctx["period"]):
        return []

    cur_row = ctx[ctx["period"] == shock_period].iloc[0]
    cur_val = float(cur_row["value"])

    prior = ctx[ctx["period_date"] < cur_row["period_date"]]
    baseline_slice = prior.tail(6)
    if baseline_slice.empty:
        return []

    baseline = float(baseline_slice["value"].mean())
    delta = cur_val - baseline

    summary = (
        f"Cash balance in {shock_period} is {cur_val:,.0f} vs baseline "
        f"{baseline:,.0f} over the prior {len(baseline_slice)} months, "
        f"a drop of {delta:,.0f}."
    )

    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "period",
        "driver_key": shock_period,
        "contribution_abs": float(delta),
        "contribution_pct": 1.0,
        "context_periods": [
            {"period": str(r["period"]), "value": float(r["value"])}
            for _, r in ctx.tail(12).iterrows()
        ],
        "summary": summary,
        "confidence": 0.9,
    }]


def build_rca_for_cash_volatility_shift(
    event: dict,
    ctx: pd.DataFrame,
    hist_window: int = 12,
    recent_window: int = 3,
) -> list[dict]:
    """
    CASHVOLATILITYREGIMESHIFT:
    Recent cash highly volatile vs historical window.
    ctx: METRIC_MART slice for cashbalance (company, overall) with period + value.
    """
    if ctx is None or ctx.empty:
        return []

    ctx = ctx.sort_values("period_date")

    if len(ctx) < hist_window + recent_window:
        baseline = ctx.iloc[:-recent_window].copy()
        recent = ctx.iloc[-recent_window:].copy()
    else:
        baseline = ctx.iloc[-(hist_window + recent_window):-recent_window].copy()
        recent = ctx.iloc[-recent_window:].copy()

    base_mean = float(baseline["value"].mean())
    base_std = float(baseline["value"].std(ddof=0) or 1.0)

    rows: list[dict] = []
    for rank, r in enumerate(recent.itertuples(index=False), start=1):
        dev = float(r.value - base_mean)
        z = float(dev / base_std) if base_std else 0.0

        summary = (
            f"Cash in {r.period} is {r.value:,.0f}, {dev:+,.0f} vs baseline mean "
            f"{base_mean:,.0f} (~{z:.1f} standard deviations), contributing to the "
            "high-volatility cash regime."
        )

        rows.append(
            {
                "anomaly_id": event["event_key"],
                "company_id": event["company_id"],
                "rule_id": event["rule_id"],
                "hypothesis_rank": rank,
                "driver_dimension": "period",
                "driver_key": r.period,
                "contribution_abs": dev,
                "contribution_pct": 0.0,
                "context_periods": [
                    {"period": str(p["period"]), "value": float(p["value"])}
                    for _, p in ctx.tail(hist_window + recent_window).iterrows()
                ],
                "summary": summary,
                "confidence": 0.85,
            }
        )

    return rows


# ---------- Payments: B1 / B2 ----------

def build_rca_for_duplicate_payment_exact(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B1 – DUPLICATEPAYMENTEXACT:
    Exact duplicates: same vendor, same amount, near-identical dates.
    """
    if txns is None or txns.empty:
        return []

    vendor_id = event.get("entity_id")
    n = len(txns)
    total_amt = float(txns["amount"].sum() or 0.0)

    summary = (
        f"Detected {n} payments to vendor {vendor_id} with identical amount "
        f"and near-identical dates, indicating a duplicate payment control "
        f"failure for {total_amt:,.0f} of spend."
    )

    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "process_control",
        "driver_key": "duplicate_payment_exact",
        "txn_count": n,
        "contribution_abs": total_amt,
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "payments_tiny",
            "payment_ids": txns["payment_id"].dropna().tolist()
            if "payment_id" in txns.columns else [],
            "vendor_ids": [vendor_id],
        },
        "summary": summary,
        "confidence": 0.9,
    }]


def build_rca_for_duplicate_payment_near_match(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B2 – NEARDUPLICATEPAYMENT:
    Near-duplicates: same vendor, similar amount, close dates.
    """
    if txns is None or txns.empty:
        return []

    vendor_id = event.get("entity_id")
    n = len(txns)
    total_amt = float(txns["amount"].sum() or 0.0)

    summary = (
        f"Detected {n} near-duplicate payments to vendor {vendor_id} with "
        f"similar amounts and close dates, suggesting gaps in fuzzy duplicate "
        f"checks or invoice normalization for about {total_amt:,.0f} of spend."
    )

    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "process_control",
        "driver_key": "duplicate_payment_near_match",
        "txn_count": n,
        "contribution_abs": total_amt,
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "payments_tiny",
            "payment_ids": txns["payment_id"].dropna().tolist()
            if "payment_id" in txns.columns else [],
            "vendor_ids": [vendor_id],
        },
        "summary": summary,
        "confidence": 0.85,
    }]


# ---------- GL Control: B3–B6 ----------

def build_rca_for_backdated_posting(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B3 – BACKDATEDPOSTING:
    Company-level: journals with txn→posting lag over threshold.
    """
    if txns is None or txns.empty:
        return []

    worst = txns.sort_values("lag_days", ascending=False).iloc[0]
    max_lag = int(worst["lag_days"])
    threshold = int(event.get("lag_threshold_days", 7))
    n = len(txns)

    summary = (
        f"{n} journals in {event['period']} were posted more than {threshold} days "
        f"after their transaction dates; the worst is {worst['journal_entry_id']} "
        f"with a lag of {max_lag} days, indicating backdating risk."
    )

    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "cutoff_control",
        "driver_key": f"backdating_gt_{threshold}_days",
        "txn_count": n,
        "contribution_abs": float(max_lag),
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "journal_entries_tiny",
            "journal_ids": txns["journal_entry_id"].tolist(),
        },
        "summary": summary,
        "confidence": 0.9,
    }]


def build_rca_for_late_posting(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B4 – LATEPOSTING:
    Company-level late posting for a period.
    """
    if txns is None or txns.empty:
        return []

    days_after_close = int(event.get("days_after_close", 0))
    period = event["period"]
    n = len(txns)

    summary = (
        f"{n} journals affecting period {period} were posted after the defined "
        f"close window (approx. {days_after_close} days late), indicating weak "
        f"period-end cutoff controls."
    )

    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "cutoff_control",
        "driver_key": f"late_posting_{days_after_close}_days",
        "txn_count": n,
        "contribution_abs": float(days_after_close),
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "journal_entries_tiny",
            "journal_ids": txns["journal_entry_id"].tolist(),
        },
        "summary": summary,
        "confidence": 0.85,
    }]


def build_rca_for_abnormal_posting_time(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B5 – ABNORMALPOSTINGTIME:
    Off-hours postings in the period.
    """
    if txns is None or txns.empty:
        return []

    n = len(txns)
    sample = txns.iloc[0]
    ts = sample["posting_ts"]

    summary = (
        f"{n} journals in {event['period']} were posted outside normal hours; "
        f"example: {sample['journal_entry_id']} at {ts}, increasing the risk of "
        f"low-visibility manual adjustments."
    )

    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "timing_control",
        "driver_key": "off_hours_postings",
        "txn_count": n,
        "contribution_abs": float(n),
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "journal_entries_tiny",
            "journal_ids": txns["journal_entry_id"].tolist(),
        },
        "summary": summary,
        "confidence": 0.85,
    }]


def build_rca_for_journal_entry_spike(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B6 – JOURNAL_ENTRY_SPIKE:
    Spike in manual journal entries for a given period.
    Uses total count vs baseline if present on event, otherwise just count.
    """
    if txns is None or txns.empty:
        return []

    count_in_period = len(txns)
    baseline_avg = float(event.get("baseline_avg", 0.0))
    period = event["period"]

    summary = (
        f"In period {period}, {count_in_period} manual journal entries were posted "
        f"vs a typical baseline of ~{baseline_avg:.0f}, indicating a spike in "
        f"manual adjustment activity."
    )

    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "volume_control",
        "driver_key": f"journal_spike_{period}",
        "txn_count": count_in_period,
        "contribution_abs": float(count_in_period),
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "journal_entries_tiny",
            "journal_ids": txns["journal_entry_id"].tolist(),
        },
        "summary": summary,
        "confidence": 0.9,
    }]


# ---------- GL Control: B7–B9 ----------

def build_rca_for_excessive_reclass(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B7 – EXCESSIVERECLASS:
    Concentrated reclassification activity by entry_type (or account).
    """
    if txns is None or txns.empty:
        return []

    grp = (
        txns.groupby("entry_type", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
    )
    total = float(grp["amount"].sum() or 1.0)

    rows: List[Dict[str, Any]] = []
    for rank, r in enumerate(grp.itertuples(index=False), start=1):
        etype = r.entry_type
        contribution_abs = float(r.amount)
        contribution_pct = float(contribution_abs / total)

        mask = txns["entry_type"] == etype
        summary = (
            f"In {event['period']}, reclass entries of type '{etype}' total "
            f"{contribution_abs:,.0f} ({contribution_pct:.0%} of reclass volume), "
            "indicating concentrated reclassification activity."
        )

        rows.append({
            "anomaly_id": event["event_key"],
            "company_id": event["company_id"],
            "rule_id": event["rule_id"],
            "hypothesis_rank": rank,
            "driver_dimension": "entry_type",
            "driver_key": etype,
            "txn_count": int(mask.sum()),
            "contribution_abs": contribution_abs,
            "contribution_pct": contribution_pct,
            "evidence_refs": {
                "table": "journal_entries_tiny",
                "journal_ids": txns.loc[mask, "journal_entry_id"].tolist(),
            },
            "summary": summary,
            "confidence": 0.9,
        })

    return rows


def build_rca_for_unusual_adjustment_freq(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B8 – UNUSUALADJUSTMENTFREQ:
    Summarize unusually high frequency of adjustment entries vs baseline.
    """
    if txns is None or txns.empty:
        return []

    n = len(txns)
    baseline_avg = float(event.get("baseline_avg", 0.0))
    period = str(event["period"])

    summary = (
        f"In period {period}, {n} adjustment entries were posted vs a typical "
        f"baseline of ~{baseline_avg:.0f}, indicating unusually frequent "
        "manual GL adjustments."
    )

    return [{
        "anomaly_id": event["event_key"],
        "company_id": event["company_id"],
        "rule_id": event["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "volume_control",
        "driver_key": f"adjustment_freq_{period}",
        "txn_count": n,
        "contribution_abs": float(n),
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "journal_entries_tiny",
            "journal_ids": txns["journal_entry_id"].tolist(),
        },
        "summary": summary,
        "confidence": 0.85,
    }]


def build_rca_for_new_counterparty_material_activity(
    event: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B9 – NEWCOUNTERPARTYMATERIALACTIVITY:
    Material GL volume for a new/dormant counterparty.
    """
    if txns is None or txns.empty:
        return []

    counterparty_id = event["entity_id"]
    period = str(event["period"])

    txns_sorted = txns.reindex(
        txns["amount"].abs().sort_values(ascending=False).index
    )
    total = float(txns_sorted["amount"].abs().sum() or 1.0)

    rows: List[Dict[str, Any]] = []
    for rank, r in enumerate(txns_sorted.itertuples(index=False), start=1):
        contribution_abs = float(abs(r.amount))
        contribution_pct = float(contribution_abs / total)

        summary = (
            f"In {period}, journal {r.journal_entry_id} contributes "
            f"{contribution_abs:,.0f} ({contribution_pct:.0%} of GL activity) "
            f"while new counterparty {counterparty_id} already shows "
            f"material volume of {event['current_value']:,.0f} in "
            "counterparty activity."
        )

        rows.append({
            "anomaly_id": event["event_key"],
            "company_id": event["company_id"],
            "rule_id": event["rule_id"],
            "hypothesis_rank": rank,
            "driver_dimension": "journal_entry",
            "driver_key": r.journal_entry_id,
            "txn_count": 1,
            "contribution_abs": contribution_abs,
            "contribution_pct": contribution_pct,
            "evidence_refs": {
                "table": "journal_entries_tiny",
                "journal_ids": [r.journal_entry_id],
            },
            "summary": summary,
            "confidence": 0.85,
        })

    return rows


# ---------- B10 – MISSED_OR_LATE_INVOICE ----------

def build_rca_for_missed_or_late_invoice(
    ev: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    B10 – MISSED_OR_LATE_INVOICE:
    Revenue leakage / delay from missed or late invoices.
    """
    if txns is None or txns.empty:
        return [{
            "anomaly_id": ev["event_key"],
            "company_id": ev["company_id"],
            "rule_id": ev["rule_id"],
            "hypothesis_rank": 1,
            "driver_dimension": "customer",
            "driver_key": ev["entity_id"],
            "txn_count": 0,
            "contribution_abs": 0.0,
            "contribution_pct": 0.0,
            "evidence_refs": {},
            "summary": (
                f"Customer {ev['entity_id']} has a broken invoice cadence in "
                f"{ev['period']} with no matching GL activity, indicating "
                "potential unbilled revenue."
            ),
            "confidence": 0.7,
        }]

    period = str(ev["period"])
    customer = ev["entity_id"]

    total_amt = float(txns["amount"].sum() or 0.0)
    n = len(txns)

    if "account_type" in txns.columns:
        ar_rev = txns[txns["account_type"].isin(["Accounts Receivable", "Revenue"])]
        ar_rev_amt = float(ar_rev["amount"].sum() or 0.0)
    else:
        ar_rev_amt = total_amt

    summary = (
        f"Expected invoice for customer {customer} in {period} is missing or late. "
        f"GL shows {n} journal entries totaling {total_amt:,.0f} in this period, "
        "indicating billing is out of sync with service delivery and creating "
        "risk of revenue delay or leakage."
    )

    return [{
        "anomaly_id": ev["event_key"],
        "company_id": ev["company_id"],
        "rule_id": ev["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "customer",
        "driver_key": customer,
        "txn_count": n,
        "contribution_abs": ar_rev_amt,
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "journal_entries_tiny",
            "journal_ids": txns.get("journal_entry_id", pd.Series(dtype=object)).tolist(),
        },
        "summary": summary,
        "confidence": 0.85,
    }]


# ---------- B11 – EXPENSE_WRONG_ACCOUNT ----------

def build_rca_for_expense_wrong_account(
    ev: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    if txns is None or txns.empty:
        return []

    cur = txns[txns["is_current_txn"]]
    if cur.empty:
        return []

    vendor_id = cur["vendor_id"].iloc[0]
    txn_ids = cur["transaction_id"].unique().tolist()
    txn_label = ", ".join(txn_ids)

    cur_account = cur["account_id"].iloc[0]
    cur_amount = float(cur["amount"].sum())

    vendor_status = cur.get("status", pd.Series(["unknown"])).iloc[0]
    created_at = cur.get("created_at", pd.Series([None])).iloc[0]

    hist = (
        txns[~txns["is_current_txn"]]
        .groupby("account_id", as_index=False)
        .agg(count_txns=("amount", "size"), total_amount=("amount", "sum"))
    )

    if not hist.empty:
        vendor_total = hist["total_amount"].sum()
        hist["share_of_vendor_spend"] = hist["total_amount"] / (vendor_total or 1.0)
        top_accounts = hist.sort_values("share_of_vendor_spend", ascending=False).head(3)
        top_descr = ", ".join(
            f"{row.account_id} ({row.share_of_vendor_spend:.0%})"
            for row in top_accounts.itertuples()
        )
    else:
        top_descr = "no prior account history"

    summary = (
        f"Vendor {vendor_id} (status {vendor_status}, created {created_at}) bill(s) "
        f"{txn_label} are posted to account {cur_account} for {cur_amount:,.0f}, "
        f"which is unusual versus this vendor's normal accounts: {top_descr}. "
        "This suggests the expense is mapped to the wrong GL account and distorts margins."
    )

    return [{
        "anomaly_id": ev["event_key"],
        "company_id": ev["company_id"],
        "rule_id": ev["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "vendor",
        "driver_key": vendor_id,
        "txn_count": int(len(txns)),
        "contribution_abs": cur_amount,
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "bills_tiny",
            "transaction_ids": txns["transaction_id"].unique().tolist(),
        },
        "summary": summary,
        "confidence": 0.9,
    }]


# ---------- B12 – INCORRECT_ACCOUNT_MAPPING ----------

def build_rca_for_incorrect_account_mapping(
    ev: Dict[str, Any],
    txns: pd.DataFrame,
) -> List[Dict[str, Any]]:
    if txns is None or txns.empty:
        return []

    company_id = ev["company_id"]
    account_key = ev["entity_id"]

    history = (
        txns[["run_id", "target_account"]]
        .drop_duplicates()
        .itertuples()
    )
    hist_str = ", ".join(f"{row.run_id}→{row.target_account}" for row in history)

    summary = (
        f"Account {account_key} has inconsistent mapping across runs "
        f"({hist_str}), so the same source account is routed to different "
        "target accounts over time, changing report lines even when "
        "underlying activity is stable."
    )

    return [{
        "anomaly_id": ev["event_key"],
        "company_id": company_id,
        "rule_id": ev["rule_id"],
        "hypothesis_rank": 1,
        "driver_dimension": "account_key",
        "driver_key": account_key,
        "txn_count": int(len(txns)),
        "contribution_abs": 0.0,
        "contribution_pct": 1.0,
        "evidence_refs": {
            "table": "account_mapping_runs_tiny",
            "source_account": account_key,
        },
        "summary": summary,
        "confidence": 0.9,
    }]
