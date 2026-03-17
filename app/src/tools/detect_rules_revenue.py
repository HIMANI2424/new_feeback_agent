import pandas as pd
from typing import List, Dict, Any, Optional

from datetime import datetime

from app.src.tools.anomaly_build import build_anomaly_row
from app.src.core.config import METRIC_THRESHOLDS
from app.src.tools.metrics import METRIC_MART


def _get_thresholds(metric_key: str) -> Dict[str, float]:
    cfg = METRIC_THRESHOLDS.get(metric_key, {})
    return {
        "min_abs": cfg.get("min_abs", 500.0),
        "min_pct": cfg.get("min_pct", 0.05),
    }


# ---------- Helper: derived revenue_by_customer (simple split) ----------
def build_revenue_by_customer_from_overall(
    mart: pd.DataFrame,
    company_id: str,
) -> pd.DataFrame:
    """
    Use real revenue_by_customer series from the Metric Mart.
    """
    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "revenue_by_customer")
    ].copy()

    df = df.sort_values(["company_id", "period_date", "entity_id"]).reset_index(drop=True)
    return df


# ---------- Rule A1: Customer-level revenue drop ----------
def detect_rev_customer_drop_simple(
    series_df: pd.DataFrame,
    window: int,
    min_abs: float,
    min_pct: float,
) -> List[Dict[str, Any]]:
    if series_df.empty:
        return []

    anomalies: List[Dict[str, Any]] = []

    for customer_id, g in series_df.groupby("entity_id"):
        g = g.sort_values("period_date").reset_index(drop=True)

        g["baseline_value"] = (
            g["value"].shift(1).rolling(window=window, min_periods=window).mean()
        )
        g["baseline_period"] = g["period"].shift(1)

        for _, row in g.iterrows():
            baseline_value = row["baseline_value"]
            baseline_period = row["baseline_period"]
            if pd.isna(baseline_value):
                continue

            current_value = float(row["value"])
            if current_value >= baseline_value:
                continue  # only drops

            delta_abs = current_value - baseline_value
            delta_pct = (delta_abs / baseline_value) if baseline_value != 0 else 0.0

            if abs(delta_abs) < min_abs or abs(delta_pct) < min_pct:
                continue

            ev = build_anomaly_row(
                company_id=row["company_id"],
                metric_domain="revenue",
                metric_id="revenuebycustomer",  # match metric_mart key
                period=str(row["period"]),
                entity_type="customer",
                entity_id=str(customer_id),
                baseline_period=str(baseline_period),
                baseline_value=float(baseline_value),
                current_value=current_value,
                rule_id="REVCUSTOMERDROP",
                min_abs=min_abs,
                min_pct=min_pct,
            )
            anomalies.append(ev)

    return anomalies


# ---------- Rule A2: Customer-level revenue surge ----------
def detect_rev_customer_surge_simple(
    series_df: pd.DataFrame,
    window: int,
    min_abs: float,
    min_pct: float,
) -> List[Dict[str, Any]]:
    """
    Detect revenue surges (increases above baseline).
    Mirror of detect_rev_customer_drop_simple but for positive deltas.
    """
    if series_df.empty:
        return []

    anomalies: List[Dict[str, Any]] = []

    for customer_id, g in series_df.groupby("entity_id"):
        g = g.sort_values("period_date").reset_index(drop=True)

        g["baseline_value"] = (
            g["value"].shift(1).rolling(window=window, min_periods=window).mean()
        )
        g["baseline_period"] = g["period"].shift(1)

        for _, row in g.iterrows():
            baseline_value = row["baseline_value"]
            baseline_period = row["baseline_period"]
            if pd.isna(baseline_value):
                continue

            current_value = float(row["value"])
            if current_value <= baseline_value:
                continue  # only surges

            delta_abs = current_value - baseline_value
            delta_pct = (delta_abs / baseline_value) if baseline_value != 0 else 0.0

            if abs(delta_abs) < min_abs or abs(delta_pct) < min_pct:
                continue

            ev = build_anomaly_row(
                company_id=row["company_id"],
                metric_domain="revenue",
                metric_id="revenuebycustomer",  # match metric_mart key
                period=str(row["period"]),
                entity_type="customer",
                entity_id=str(customer_id),
                baseline_period=str(baseline_period),
                baseline_value=float(baseline_value),
                current_value=current_value,
                rule_id="REVCUSTOMERSURGE",
                min_abs=min_abs,
                min_pct=min_pct,
            )
            anomalies.append(ev)

    return anomalies


# ---------- Rule B1: Revenue concentration shift (top-N share jump) ----------
def detect_rev_concentration_shift(
    mart: pd.DataFrame,
    company_id: str,
    window: int = 3,
    min_share_shift: float = 0.05,  # 5% share point jump
) -> List[Dict[str, Any]]:
    """
    Detect when a customer's share of total revenue shifts significantly.
    """
    # Get revenue_by_customer
    rev_by_cust = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "revenue_by_customer")
    ].copy()

    if rev_by_cust.empty:
        return []

    # Get total revenue
    rev_total = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "revenue_monthly")
    ][["period", "period_date", "value"]].rename(columns={"value": "total_revenue"})

    # Merge to calculate shares
    rev_by_cust = rev_by_cust.merge(rev_total, on=["period", "period_date"], how="left")
    rev_by_cust["share"] = rev_by_cust["value"] / rev_by_cust["total_revenue"]

    anomalies: List[Dict[str, Any]] = []

    for customer_id, g in rev_by_cust.groupby("entity_id"):
        g = g.sort_values("period_date").reset_index(drop=True)

        # Baseline share = rolling average of previous window periods
        g["baseline_share"] = (
            g["share"].shift(1).rolling(window=window, min_periods=window).mean()
        )
        g["baseline_period"] = g["period"].shift(1)

        for _, row in g.iterrows():
            baseline_share = row["baseline_share"]
            if pd.isna(baseline_share):
                continue

            current_share = float(row["share"])
            share_shift = current_share - baseline_share

            if abs(share_shift) < min_share_shift:
                continue

            ev = build_anomaly_row(
                company_id=row["company_id"],
                metric_domain="revenue",
                metric_id="revenueconcentration",  # normalized name
                period=str(row["period"]),
                entity_type="customer",
                entity_id=str(customer_id),
                baseline_period=str(row["baseline_period"]),
                baseline_value=float(baseline_share * 100),  # %
                current_value=float(current_share * 100),    # %
                rule_id="REVCONCENTRATIONSHIFT",
                min_abs=min_share_shift * 100,
                min_pct=0.0,
            )
            anomalies.append(ev)

    return anomalies


# ---------- Rule C1: Revenue volatility regime shift ----------
def detect_rev_volatility_regime_shift(
    mart: pd.DataFrame,
    company_id: str,
    hist_window: int = 12,
    recent_window: int = 3,
    volatility_ratio_threshold: float = 2.0,
) -> List[Dict[str, Any]]:
    """
    Detect when a customer's revenue becomes significantly MORE VOLATILE recently.
    """
    rev_by_cust = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "revenue_by_customer")
    ].copy()

    if rev_by_cust.empty:
        return []

    anomalies: List[Dict[str, Any]] = []

    for customer_id, g in rev_by_cust.groupby("entity_id"):
        g = g.sort_values("period_date").reset_index(drop=True)

        if len(g) < hist_window + recent_window:
            continue

        hist_data = g.iloc[:-recent_window]
        recent_data = g.iloc[-recent_window:]

        hist_changes = hist_data["value"].pct_change().dropna()
        recent_changes = recent_data["value"].pct_change().dropna()

        if len(hist_changes) < 2 or len(recent_changes) < 2:
            continue

        hist_volatility = hist_changes.std()
        recent_volatility = recent_changes.std()

        if hist_volatility < 0.001:
            continue

        volatility_ratio = recent_volatility / hist_volatility

        if volatility_ratio < volatility_ratio_threshold:
            continue

        ev = build_anomaly_row(
            company_id=g.iloc[-1]["company_id"],
            metric_domain="revenue",
            metric_id="revenuebycustomer",  # match metric_mart key
            period=str(g.iloc[-1]["period"]),
            entity_type="customer",
            entity_id=str(customer_id),
            baseline_period=f"{hist_window}mo_hist",
            baseline_value=float(hist_volatility * 100),   # %
            current_value=float(recent_volatility * 100),  # %
            rule_id="REVVOLATILITYREGIMESHIFT",
            min_abs=volatility_ratio_threshold,
            min_pct=0.0,
        )
        anomalies.append(ev)

    return anomalies


# ---------- Rule D1: Customer churn behavior (revenue near-zero) ----------
def detect_customer_churn_behavior(
    mart: pd.DataFrame,
    company_id: str,
    baseline_months_back: int = 7,
    baseline_window: int = 6,
    churn_threshold_pct: float = 0.10,
    min_baseline_value: float = 1000.0,
) -> List[Dict[str, Any]]:
    """
    Detect customers whose revenue has dropped to near-zero (churn/defection).
    """
    rev_by_cust = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "revenue_by_customer")
    ].copy()

    if rev_by_cust.empty:
        return []

    anomalies: List[Dict[str, Any]] = []

    for customer_id, g in rev_by_cust.groupby("entity_id"):
        g = g.sort_values("period_date").reset_index(drop=True)

        if len(g) < baseline_months_back + baseline_window:
            continue

        baseline_end_idx = len(g) - baseline_months_back
        baseline_start_idx = baseline_end_idx - baseline_window

        if baseline_start_idx < 0:
            continue

        baseline_revenue = g.iloc[baseline_start_idx:baseline_end_idx]["value"].mean()

        if baseline_revenue < min_baseline_value:
            continue

        current_revenue = float(g.iloc[-1]["value"])
        churn_threshold = baseline_revenue * churn_threshold_pct

        if current_revenue >= churn_threshold:
            continue

        ev = build_anomaly_row(
            company_id=g.iloc[-1]["company_id"],
            metric_domain="revenue",
            metric_id="revenuebycustomer",  # match metric_mart key
            period=str(g.iloc[-1]["period"]),
            entity_type="customer",
            entity_id=str(customer_id),
            baseline_period="hist_7-13mo_back",
            baseline_value=float(baseline_revenue),
            current_value=current_revenue,
            rule_id="CUSTOMERCHURNBEHAVIOR",
            min_abs=churn_threshold,
            min_pct=churn_threshold_pct,
        )
        anomalies.append(ev)

    return anomalies
