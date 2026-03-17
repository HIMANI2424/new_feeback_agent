from typing import List, Dict, Any
import pandas as pd


def detect_new_counterparty_material_activity_demo(
    df: pd.DataFrame,
    company_id: str,
    counterparty_col: str,
    date_col: str,
    amount_col: str,
    min_material_amount: float = 1000.0,
) -> List[Dict[str, Any]]:
    """
    B9 demo: NEW_COUNTERPARTYMATERIALACTIVITY

    df columns: company_id, <counterparty_col>, <date_col>, <amount_col>

    Logic:
      - For each counterparty, find its first transaction date.
      - Sum amount on that first date.
      - If sum >= min_material_amount, emit one event.
    """
    df = df[df["company_id"] == company_id].copy()
    if df.empty:
        return []

    df[date_col] = pd.to_datetime(df[date_col])

    # First date per counterparty
    first_dates = (
        df.groupby(counterparty_col)[date_col]
        .min()
        .reset_index()
        .rename(columns={date_col: "first_date"})
    )
    df = df.merge(first_dates, on=counterparty_col, how="left")

    # Volume on the first date
    first_day_vol = (
        df[df[date_col] == df["first_date"]]
        .groupby([counterparty_col, "first_date"])
        [amount_col]
        .sum()
        .reset_index()
        .rename(columns={amount_col: "first_day_amount"})
    )

    events: List[Dict[str, Any]] = []
    for _, row in first_day_vol.iterrows():
        if row["first_day_amount"] < min_material_amount:
            continue

        counterparty_key = row[counterparty_col]
        first_date_str = row["first_date"].strftime("%Y-%m-%d")

        events.append(
            {
                "company_id": company_id,
                "metric_id": "counterpartyactivity",
                "period": first_date_str,
                "entity_type": "counterparty",
                "entity_id": str(counterparty_key),
                "domain": "counterparty",
                "class": "B",
                "rule_id": "NEWCOUNTERPARTYMATERIALACTIVITY",
                "baseline_period": None,
                "baseline_value": None,
                "current_value": float(row["first_day_amount"]),
                "delta_abs": None,
                "delta_pct": None,
                "materiality_score": float(row["first_day_amount"]),
                "created_at": pd.Timestamp.utcnow(),
                "extra_json": {},
            }
        )
    return events
