from typing import List, Dict, Any
import pandas as pd

def detect_duplicate_payment(
    mart: pd.DataFrame,
    company_id: str,
    metric_key: str = "payment_similarity_index",
    min_jump_abs: float = 0.3,
    min_jump_pct: float = 5.0,
) -> List[Dict[str, Any]]:
    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == metric_key)
        & (mart["entity_type"] == "overall")
    ].copy()

    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values("period_date").reset_index(drop=True)

    if len(df) < 3:
        return []

    events = []
    for i in range(1, len(df)):
        baseline_slice = df.iloc[:i]
        recent_row = df.iloc[i : i + 1]

        baseline = float(baseline_slice["value"].mean())
        recent = float(recent_row["value"].iloc[0])

        if baseline <= 0:
            continue

        abs_jump = recent - baseline
        pct_jump = recent / baseline

        if abs_jump < min_jump_abs or pct_jump < min_jump_pct:
            continue

        last_row = recent_row.iloc[0]
        events.append(
            {
                "rule_id": "DUPLICATEPAYMENT",
                "metric_domain": "payments",
                "metric_key": metric_key,
                "company_id": company_id,
                "entity_type": "overall",
                "entity_id": company_id,
                "period": last_row["period"],
                "baseline_similarity": baseline,
                "recent_similarity": recent,
                "variance_abs": abs_jump,
                "variance_multiple": pct_jump,
                "severity": "high" if pct_jump >= 10.0 else "medium",
            }
        )

    return events
