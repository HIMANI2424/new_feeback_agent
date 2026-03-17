from typing import List, Dict, Any
import pandas as pd


def detect_ar_customer_spike(
    mart: pd.DataFrame,
    company_id: str,
    window: int = 3,
    min_abs: float = 5_000.0,
    min_pct: float = 0.20,
) -> List[Dict[str, Any]]:
    """
    ARCUSTOMERSPIKE:
    Customer-level AR balance spike vs that customer's baseline.

    Metric mart input: ar_balance_by_customer
    Detection grain: company_id, period, customer_id
    """
    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "ar_balance_by_customer")
    ].copy()

    if df.empty:
        return []

    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values(["entity_id", "period_date"])

    events: List[Dict[str, Any]] = []

    for cust_id, g in df.groupby("entity_id"):
        g = g.reset_index(drop=True)
        if len(g) <= window:
            continue

        for i in range(window, len(g)):
            hist = g.iloc[i - window : i]
            current_row = g.iloc[i]

            baseline = float(hist["value"].mean())
            current = float(current_row["value"])

            abs_change = current - baseline
            if baseline <= 0:
                continue
            pct_change = abs_change / baseline

            if abs_change < min_abs or pct_change < min_pct:
                continue

            events.append(
                {
                    "rule_id": "ARCUSTOMERSPIKE",
                    "metric_domain": "ar_dso",
                    "metric_key": "ar_balance_by_customer",
                    "company_id": company_id,
                    "entity_type": "customer",
                    "entity_id": cust_id,
                    "period": current_row["period"],
                    "baseline_value": baseline,
                    "current_value": current,
                    "variance_abs": abs_change,
                    "variance_pct": pct_change * 100.0,
                    "severity": "high" if pct_change >= 0.5 else "medium",
                }
            )

    return events


def detect_dso_creep_customer(
    mart: pd.DataFrame,
    company_id: str,
    window: int = 6,
    min_slope: float = 0.15,           # min days-per-month upward slope
    min_total_increase: float = 2.0,   # minimum total days increase over window
) -> List[Dict[str, Any]]:
    """
    DSOCREEPCUSTOMER:
    Customers slowly paying later (days-to-pay trending up).

    Metric mart input: dso_by_customer
    Detection grain: company_id, period, customer_id
    """
    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "dso_by_customer")
    ].copy()

    if df.empty:
        return []

    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values(["entity_id", "period_date"])

    events: List[Dict[str, Any]] = []

    for cust_id, g in df.groupby("entity_id"):
        g = g.reset_index(drop=True)
        if len(g) <= window:
            continue

        window_slice = g.tail(window).reset_index(drop=True)
        d0 = float(window_slice["value"].iloc[0])
        dN = float(window_slice["value"].iloc[-1])

        total_increase = dN - d0
        if total_increase < min_total_increase:
            continue

        slope = total_increase / (window - 1)

        if slope < min_slope:
            continue

        last_row = window_slice.iloc[-1]

        events.append(
            {
                "rule_id": "DSOCREEPCUSTOMER",
                "metric_domain": "ar_dso",
                "metric_key": "dso_by_customer",
                "company_id": company_id,
                "entity_type": "customer",
                "entity_id": cust_id,
                "period": last_row["period"],
                "baseline_dso": d0,
                "current_dso": dN,
                "total_increase_days": total_increase,
                "slope_days_per_month": slope,
                "severity": "high" if total_increase >= 5.0 else "medium",
            }
        )

    return events


def detect_ar_aging_structural_shift(
    mart: pd.DataFrame,
    company_id: str,
    metric_key: str = "ar_aging_60_plus_share",
    baseline_window: int = 6,
    recent_window: int = 3,
    min_jump_abs: float = 0.05,   # e.g. +5 percentage points
    min_jump_pct: float = 0.30,   # e.g. +30% vs baseline
) -> List[Dict[str, Any]]:
    """
    ARAGINGSTRUCTURALSHIFT:
    60+/90+ AR bucket share jumps structurally vs history.

    Metric mart input: ar_aging_60_plus_share (or 90+ analog)
    Detection grain: company_id (overall)
    """
    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == metric_key)
        & (mart["entity_type"] == "overall")
    ].copy()

    if len(df) < baseline_window + recent_window:
        return []

    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values("period_date").reset_index(drop=True)

    baseline_slice = df.iloc[:baseline_window]
    recent_slice = df.iloc[-recent_window:]

    baseline = float(baseline_slice["value"].mean())
    recent = float(recent_slice["value"].mean())

    abs_jump = recent - baseline
    if baseline <= 0:
        return []

    pct_jump = abs_jump / baseline

    if abs_jump < min_jump_abs or pct_jump < min_jump_pct:
        return []

    last_row = recent_slice.iloc[-1]

    return [
        {
            "rule_id": "ARAGINGSTRUCTURALSHIFT",
            "metric_domain": "ar_dso",
            "metric_key": metric_key,
            "company_id": company_id,
            "entity_type": "overall",
            "entity_id": company_id,
            "period": last_row["period"],
            "baseline_share": baseline,
            "recent_share": recent,
            "variance_abs": abs_jump,
            "variance_pct": pct_jump * 100.0,
            "severity": "high" if pct_jump >= 1.0 else "medium",
        }
    ]


def detect_chronic_delinquency(
    mart: pd.DataFrame,
    company_id: str,
    window: int = 12,            # look at last 12 months
    min_high_frac: float = 0.3,  # must be “late” in at least 30% of them
    late_factor: float = 1.02,   # “late” = DSO > 1.02× customer median
) -> List[Dict[str, Any]]:
    """
    CHRONICDELINQUENCY:
    Customers repeatedly late (persistent high days-to-pay).

    Metric mart input: dso_by_customer
    Detection grain: company_id, period, customer_id
    """
    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == "dso_by_customer")
    ].copy()

    if df.empty:
        return []

    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values(["entity_id", "period_date"])

    events: List[Dict[str, Any]] = []

    for cust_id, g in df.groupby("entity_id"):
        g = g.reset_index(drop=True)
        if len(g) < window:
            continue

        window_slice = g.tail(window).reset_index(drop=True)
        median_dso = float(window_slice["value"].median())

        if median_dso <= 0:
            continue

        late_threshold = late_factor * median_dso
        is_late = window_slice["value"] > late_threshold
        late_count = int(is_late.sum())
        late_frac = late_count / len(window_slice)

        if late_frac < min_high_frac:
            continue

        last_row = window_slice.iloc[-1]

        events.append(
            {
                "rule_id": "CHRONICDELINQUENCY",
                "metric_domain": "ar_dso",
                "metric_key": "dso_by_customer",
                "company_id": company_id,
                "entity_type": "customer",
                "entity_id": cust_id,
                "period": last_row["period"],
                "median_dso": median_dso,
                "late_threshold": late_threshold,
                "late_periods": late_count,
                "late_fraction": late_frac,
                "severity": "high" if late_frac >= 0.8 else "medium",
            }
        )

    return events
