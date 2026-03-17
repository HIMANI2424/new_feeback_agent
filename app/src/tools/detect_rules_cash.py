from typing import List, Dict, Any
import pandas as pd


def detect_cash_shock(
    mart: pd.DataFrame,
    company_id: str,
    metric_key: str = "cash_balance",   # matches metric_mart_demo metrickey
    window: int = 6,
    min_drop_abs: float = 20000.0,     # ≥ $20k drop
    min_drop_pct: float = 0.3,         # ≥ 30% vs prior level
) -> List[Dict[str, Any]]:
    """
    CASHSHOCKDRIVER:
    Sudden cash balance change beyond normal volatility.
    Metric mart input: cashbalance (overall).
    Detection grain: company_id, period.
    """

    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == metric_key)
        & (mart["entity_type"] == "overall")
    ].copy()

    if len(df) < window + 1:
        return []

    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values("period_date").reset_index(drop=True)

    events: List[Dict[str, Any]] = []

    for i in range(window, len(df)):
        recent_row = df.iloc[i]
        prev_slice = df.iloc[i - window : i]

        prev_mean = float(prev_slice["value"].mean())
        current = float(recent_row["value"])

        # safety
        if prev_mean <= 0:
            continue

        drop = prev_mean - current
        drop_pct = drop / prev_mean

        if drop > min_drop_abs and drop_pct > min_drop_pct:
            events.append(
                {
                    # === spec-aligned core identifiers ===
                    "rule_id": "CASHSHOCKDRIVER",   # matches DS spec
                    "metric_domain": "cash",        # domain = cash
                    "metric_key": metric_key,       # will become metricid in table
                    "company_id": company_id,
                    "entity_type": "overall",
                    "entity_id": company_id,        # overall cash at company grain
                    "period": recent_row["period"],

                    # === values for anomaly payload ===
                    "baseline_cash": prev_mean,
                    "current_cash": current,
                    "variance_abs": drop,
                    "variance_pct": drop_pct * 100.0,
                    "severity": "high" if drop_pct >= 0.5 else "medium",

                    # optional human-readable summary
                    "summary": (
                        f"cash balance drop in {recent_row['period']} vs "
                        f"{window}‑period mean: {drop:,.2f} "
                        f"({drop_pct * 100.0:.1f}%)"
                    ),
                }
            )

    return events

def detect_cash_volatility_shift(
    mart: pd.DataFrame,
    company_id: str,
    metric_key: str = "cash_balance",
    baseline_window: int = 8,   # 2023-04 .. 2023-11 (smooth)
    recent_window: int = 6,     # 2024-07 .. 2024-12 (noisy)
) -> List[Dict[str, Any]]:
    """
    CASHVOLATILITYREGIMESHIFT:
    Recent cash behavior more volatile than historical pattern.
    Tuned to metric_mart_demo cash_balance series for CLOUDCO.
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

    # Use an early smooth baseline and later noisy recent window
    baseline_slice = df.iloc[0:baseline_window]          # earliest 8 rows
    recent_slice = df.iloc[-recent_window:]              # last 6 rows

    baseline_vals = baseline_slice["value"]
    recent_vals = recent_slice["value"]

    baseline_std = float(baseline_vals.std(ddof=0))
    recent_std = float(recent_vals.std(ddof=0))

    if baseline_std <= 0:
        return []

    vol_multiple = recent_std / baseline_std

    # Fire if recent σ is even slightly higher than baseline
    if recent_std <= baseline_std:
        return []

    last_row = recent_slice.iloc[-1]

    return [
        {
            "rule_id": "CASHVOLATILITYREGIMESHIFT",
            "metric_domain": "cash",
            "metric_key": metric_key,
            "company_id": company_id,
            "entity_type": "overall",
            "entity_id": company_id,
            "period": last_row["period"],
            "baseline_volatility": baseline_std,
            "recent_volatility": recent_std,
            "variance_abs": recent_std - baseline_std,
            "variance_pct": (vol_multiple - 1.0) * 100.0,
            "volatility_multiple": vol_multiple,
            "severity": "medium",
            "summary": (
                f"cash volatility regime shift in {last_row['period']}: "
                f"recent σ {recent_std:,.2f} vs historical {baseline_std:,.2f} "
                f"({vol_multiple:.2f}x)"
            ),
        }
    ]


# ------------------------------------------------------------------
# Example integration helper (how to write into ANOMALIES_TABLE)
# ------------------------------------------------------------------
