"""
================================================================================
COST ANOMALY DETECTION RULES
================================================================================

This module contains all cost-related anomaly detection rules that identify:
  1. VENDOR_COST_SPIKE - Vendor total cost suddenly jumps
  2. VENDOR_COST_VOLATILITY_SHIFT - Vendor costs become erratic/noisy
  3. VENDOR_UNIT_COST_INFLATION - Vendor unit price increases (sneaky)

These rules help identify cost control issues, vendor abuse, and budget overruns.
"""

from typing import List, Dict, Any
import pandas as pd


# ================================================================================
# RULE E1: VENDOR_COST_SPIKE
# ================================================================================

def detect_vendor_cost_spike(
    mart: pd.DataFrame,
    company_id: str,
    baseline_window: int = 6,
    spike_ratio_threshold: float = 1.50,
    min_baseline_value: float = 1000.0,
) -> List[Dict[str, Any]]:
    """
    Detect when spending on a vendor SUDDENLY SPIKES.
    """

    vendor_costs = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "vendor_cost_by_vendor")
    ].copy()

    if vendor_costs.empty:
        return []

    anomalies: List[Dict[str, Any]] = []

    for vendor_id, g in vendor_costs.groupby("entity_id"):
        g = g.sort_values("period_date").reset_index(drop=True)

        if len(g) < baseline_window + 1:
            continue

        baseline_value = g.iloc[:baseline_window]["value"].mean()
        if baseline_value < min_baseline_value:
            continue

        current_cost = float(g.iloc[-1]["value"])
        spike_ratio = current_cost / baseline_value

        if spike_ratio < spike_ratio_threshold:
            continue

        ev = {
            "company_id": company_id,
            "metric_domain": "cost",
            "metric_key": "vendor_cost_by_vendor",
            "period": str(g.iloc[-1]["period"]),
            "entity_type": "vendor",
            "entity_id": str(vendor_id),
            "baseline_period": f"first_{baseline_window}mo",
            "baseline_value": float(baseline_value),
            "current_value": current_cost,
            "variance_abs": current_cost - baseline_value,
            "variance_pct": (spike_ratio - 1.0) * 100,
            "rule_id": "VENDOR_COST_SPIKE",
            "severity": "high" if spike_ratio > 2.0 else "medium",
        }
        anomalies.append(ev)

    return anomalies


# ================================================================================
# RULE E2: VENDOR_COST_VOLATILITY_SHIFT
# ================================================================================

def detect_vendor_cost_volatility_shift(
    mart: pd.DataFrame,
    company_id: str,
    hist_window: int = 12,
    recent_window: int = 3,
    volatility_ratio_threshold: float = 2.0,
) -> List[Dict[str, Any]]:
    """
    Detect when a vendor's costs become significantly MORE VOLATILE recently.
    """

    vendor_costs = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "vendor_cost_by_vendor")
    ].copy()

    if vendor_costs.empty:
        return []

    anomalies: List[Dict[str, Any]] = []

    for vendor_id, g in vendor_costs.groupby("entity_id"):
        g = g.sort_values("period_date").reset_index(drop=True)

        if len(g) < hist_window + recent_window:
            continue

        # Split into historical and recent
        hist_data = g.iloc[:-recent_window]
        recent_data = g.iloc[-recent_window:]

        # Month‑over‑month % changes
        hist_changes = hist_data["value"].pct_change().dropna()
        recent_changes = recent_data["value"].pct_change().dropna()

        if len(hist_changes) < 2 or len(recent_changes) < 1:
            continue

        hist_volatility = hist_changes.std()
        recent_volatility = recent_changes.std()

        if hist_volatility < 0.0001:
            continue

        volatility_ratio = recent_volatility / hist_volatility

        if volatility_ratio < volatility_ratio_threshold:
            continue

        ev = {
            "company_id": company_id,
            "metric_domain": "cost",
            "metric_key": "vendor_cost_by_vendor",
            "period": str(g.iloc[-1]["period"]),
            "entity_type": "vendor",
            "entity_id": str(vendor_id),
            "baseline_period": f"{hist_window}mo_hist",
            "baseline_value": float(hist_volatility * 100),
            "current_value": float(recent_volatility * 100),
            "variance_abs": float((recent_volatility - hist_volatility) * 100),
            "variance_pct": float((volatility_ratio - 1.0) * 100),
            "rule_id": "VENDOR_COST_VOLATILITY_SHIFT",
            "severity": "high" if volatility_ratio > 5.0 else "medium",
        }
        anomalies.append(ev)

    return anomalies


# ================================================================================
# RULE E3: VENDOR_UNIT_COST_INFLATION
# ================================================================================

def detect_vendor_unit_cost_inflation(
    mart: pd.DataFrame,
    company_id: str,
    baseline_window: int = 6,
    inflation_threshold: float = 0.10,
    volume_change_tolerance: float = 0.10,
    min_baseline_volume: float = 10.0,
) -> List[Dict[str, Any]]:
    """
    Detect when vendor UNIT COST increases while VOLUME stays flat.

    REQUIRES: Both vendor_cost_by_vendor AND vendor_volume_by_vendor metrics.
    """

    vendor_costs = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "vendor_cost_by_vendor")
    ].copy()

    if vendor_costs.empty:
        return []

    vendor_volumes = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "vendor_volume_by_vendor")
    ].copy()

    if vendor_volumes.empty:
        return []

    anomalies: List[Dict[str, Any]] = []

    for vendor_id in vendor_costs["entity_id"].unique():
        cost_data = (
            vendor_costs[vendor_costs["entity_id"] == vendor_id]
            .sort_values("period_date")
            .reset_index(drop=True)
        )
        volume_data = (
            vendor_volumes[vendor_volumes["entity_id"] == vendor_id]
            .sort_values("period_date")
            .reset_index(drop=True)
        )

        if len(cost_data) < baseline_window + 1 or len(volume_data) < baseline_window + 1:
            continue

        if len(cost_data) != len(volume_data):
            continue

        unit_costs = cost_data["value"] / volume_data["value"]

        baseline_unit_cost = unit_costs.iloc[:baseline_window].mean()
        baseline_volume = volume_data.iloc[:baseline_window]["value"].mean()

        if baseline_volume < min_baseline_volume:
            continue

        current_unit_cost = float(unit_costs.iloc[-1])
        current_volume = float(volume_data.iloc[-1]["value"])

        inflation_rate = (current_unit_cost - baseline_unit_cost) / baseline_unit_cost
        volume_change = (current_volume - baseline_volume) / baseline_volume

        if inflation_rate < inflation_threshold:
            continue

        if abs(volume_change) >= volume_change_tolerance:
            continue

        ev = {
            "company_id": company_id,
            "metric_domain": "cost",
            "metric_key": "vendor_unit_cost",
            "period": str(cost_data.iloc[-1]["period"]),
            "entity_type": "vendor",
            "entity_id": str(vendor_id),
            "baseline_unit_cost": float(baseline_unit_cost),
            "baseline_volume": float(baseline_volume),
            "current_unit_cost": current_unit_cost,
            "current_volume": current_volume,
            "inflation_rate": float(inflation_rate),
            "volume_change": float(volume_change),
            "variance_abs": float(current_unit_cost - baseline_unit_cost),
            "variance_pct": float(inflation_rate * 100),
            "rule_id": "VENDOR_UNIT_COST_INFLATION",
            "severity": "high" if inflation_rate > 0.20 else "medium",
        }
        anomalies.append(ev)

    return anomalies


# ================================================================================
# NEWVENDORMATERIALSPEND + VENDOR_CONCENTRATIONSHIFT
# ================================================================================

def detect_new_vendor_material_spend(
    mart: pd.DataFrame,
    company_id: str,
    baseline_window: int = 6,
    dormant_threshold: int = 6,
    min_material_threshold: float = 5000.0,
) -> List[Dict[str, Any]]:
    """
    NEWVENDORMATERIALSPEND:
    - Brand new vendors with immediate material spend
    - (Optionally) reactivated vendors after long dormancy
    Metric mart input: vendor_cost_by_vendor
    """

    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "vendor_cost_by_vendor")
    ].copy()

    if df.empty:
        return []

    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values(["entity_id", "period_date"])

    events: List[Dict[str, Any]] = []

    for vendor_id, g in df.groupby("entity_id"):
        g = g.reset_index(drop=True)

        # Case 1: only one row → brand‑new vendor
        if len(g) == 1:
            current_row = g.iloc[0]
            current_value = float(current_row["value"])
            if current_value < min_material_threshold:
                continue

            event: Dict[str, Any] = {
                "rule_id": "NEWVENDORMATERIALSPEND",
                "metric_domain": "vendor_costs",
                "metric_key": "vendor_cost_by_vendor",
                "company_id": company_id,
                "entity_type": "vendor",
                "entity_id": vendor_id,
                "period": current_row["period"],
                "current_value": current_value,
                "baseline_history": 0.0,
                "vendor_status": "new",
                "dormant_months": 0,
                "severity": "high" if current_value >= 25000 else "medium",
            }
            events.append(event)
            continue

        # Case 2: multiple rows
        current_row = g.iloc[-1]
        current_value = float(current_row["value"])
        current_period = current_row["period"]

        if current_value < min_material_threshold:
            continue

        history_before_current = g.iloc[:-1]

        if (history_before_current["value"] > 0).sum() == 0:
            baseline_history = 0.0
            vendor_status = "new"
            dormant_months = 0
        else:
            baseline_slice = history_before_current.tail(baseline_window)
            baseline_history = float(baseline_slice["value"].sum())

            if len(history_before_current) >= dormant_threshold:
                last_slice = history_before_current.tail(dormant_threshold)
                dormant_months = int((last_slice["value"] == 0.0).sum())
            else:
                dormant_months = int((history_before_current["value"] == 0.0).sum())

            if dormant_months >= dormant_threshold:
                vendor_status = "reactivated"
            else:
                continue

        event = {
            "rule_id": "NEWVENDORMATERIALSPEND",
            "metric_domain": "vendor_costs",
            "metric_key": "vendor_cost_by_vendor",
            "company_id": company_id,
            "entity_type": "vendor",
            "entity_id": vendor_id,
            "period": current_period,
            "current_value": current_value,
            "baseline_history": baseline_history,
            "vendor_status": vendor_status,
            "dormant_months": dormant_months,
            "severity": "high" if current_value >= 25000 else "medium",
        }
        events.append(event)

    return events


def detect_vendor_concentration_shift(
    mart: pd.DataFrame,
    company_id: str,
    top_n: int = 2,
    min_share_jump: float = 0.10,
) -> List[Dict[str, Any]]:
    """
    VENDOR_CONCENTRATIONSHIFT:
    Detect months where top‑N vendor cost share jumps vs the prior month.

    Metric mart input: vendor_cost_by_vendor
    """

    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "vendor_cost_by_vendor")
    ].copy()

    if df.empty:
        return []

    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values(["period_date", "entity_id"])

    totals = (
        df.groupby("period_date")["value"]
        .sum()
        .rename("total_cost")
        .reset_index()
    )
    df = df.merge(totals, on="period_date", how="left")

    df["share"] = df["value"] / df["total_cost"]

    topn = (
        df.sort_values(["period_date", "share"], ascending=[True, False])
        .groupby("period_date")
        .head(top_n)
        .groupby("period_date")["share"]
        .sum()
        .rename("topn_share")
        .reset_index()
        .sort_values("period_date")
        .reset_index(drop=True)
    )

    anomalies: List[Dict[str, Any]] = []
    for i in range(1, len(topn)):
        prev = topn.iloc[i - 1]
        curr = topn.iloc[i]

        jump = float(curr["topn_share"] - prev["topn_share"])
        if jump < min_share_jump:
            continue

        event: Dict[str, Any] = {
            "rule_id": "VENDOR_CONCENTRATIONSHIFT",
            "metric_domain": "vendor_costs",
            "metric_key": "vendor_cost_by_vendor",
            "company_id": company_id,
            "entity_type": "company",
            "entity_id": company_id,
            "period": curr["period_date"].strftime("%Y-%m"),
            "baseline_topn_share": float(prev["topn_share"]),
            "recent_topn_share": float(curr["topn_share"]),
            "share_shift": jump,
            "variance_pct": jump * 100.0,
            "severity": "high" if jump >= 0.20 else "medium",
        }
        anomalies.append(event)

    return anomalies
