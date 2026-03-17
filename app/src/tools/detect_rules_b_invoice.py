from typing import List, Dict, Any
import pandas as pd


def detect_missed_or_late_invoice_demo(
    df: pd.DataFrame,
    company_id: str,
    customer_col: str = "customer_id",
    expected_month_col: str = "expected_month",
    invoice_date_col: str = "invoice_date",
    late_days_threshold: int = 10,
) -> List[Dict[str, Any]]:
    df = df[df["company_id"] == company_id].copy()
    if df.empty:
        return []

    df[invoice_date_col] = pd.to_datetime(df[invoice_date_col])
    df["month"] = df[invoice_date_col].dt.to_period("M").astype(str)

    events: List[Dict[str, Any]] = []

    for cust, grp in df.groupby(customer_col):
        expected_months = sorted(
            grp[expected_month_col].dropna().unique().tolist()
        )

        actual_months = set(
            grp.loc[grp["amount"] > 0, invoice_date_col]
            .dt.to_period("M")
            .astype(str)
            .unique()
        )

        # missing months
        for m in expected_months:
            if m not in actual_months:
                events.append(
                    {
                        "company_id": company_id,
                        "entity_type": "customer",
                        "entity_id": cust,
                        "metric_id": "invoicecadence",
                        "rule_id": "MISSED_OR_LATE_INVOICE",
                        "period": m,
                        "current_value": 0.0,
                        "baseline_value": None,
                        "delta_abs": None,
                        "delta_pct": None,
                        "materiality_score": 1.0,
                        "created_at": pd.Timestamp.utcnow(),
                        "extra_json": {"reason": "missing_month"},
                    }
                )

        # late invoices
        for m, gmonth in grp.groupby("month"):
            exp_rows = gmonth[gmonth[expected_month_col] == m]
            if exp_rows.empty:
                continue

            expected_date = exp_rows[invoice_date_col].min().normalize()

            actual_raw = (
                gmonth.loc[gmonth["amount"] > 0, invoice_date_col]
                .min()
            )
            if pd.isna(actual_raw):
                continue

            actual_date = actual_raw.normalize()
            lag_days = (actual_date - expected_date).days
            if lag_days > late_days_threshold:
                events.append(
                    {
                        "company_id": company_id,
                        "entity_type": "customer",
                        "entity_id": cust,
                        "metric_id": "invoicecadence",
                        "rule_id": "MISSED_OR_LATE_INVOICE",
                        "period": m,
                        "current_value": float(lag_days),
                        "baseline_value": None,
                        "delta_abs": None,
                        "delta_pct": None,
                        "materiality_score": float(lag_days),
                        "created_at": pd.Timestamp.utcnow(),
                        "extra_json": {"reason": "late", "lag_days": lag_days},
                    }
                )

    return events
