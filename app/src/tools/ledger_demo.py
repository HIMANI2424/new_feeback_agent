import pandas as pd
from app.src.tools.metrics import METRIC_MART


def build_demo_payments_ledger(company_id: str = "CLOUDCO") -> pd.DataFrame:
    """
    Create a synthetic payments ledger with a couple of exact duplicates
    so B1 DUPLICATE_PAYMENT_EXACT can be tested.
    """

    base = METRIC_MART[
        (METRIC_MART["company_id"] == company_id)
        & (METRIC_MART["metric_key"] == "vendor_cost_by_vendor")
    ].copy()

    if base.empty:
        return pd.DataFrame(columns=[
            "company_id", "payment_id", "vendor_id", "payment_date", "amount", "period"
        ])

    base["period_date"] = pd.to_datetime(base["period_date"])
    base = base.sort_values(["entity_id", "period_date"]).reset_index(drop=True)

    rows = []
    payment_counter = 1

    for _, row in base.iterrows():
        vendor_id = row["entity_id"]
        period = row["period"]
        period_date = pd.to_datetime(row["period_date"])
        total_amount = float(row["value"])

        base_amount = round(total_amount / 3, 2)

        # payment 1
        rows.append(
            {
                "company_id": company_id,
                "payment_id": f"PAY-{payment_counter}",
                "vendor_id": vendor_id,
                "payment_date": period_date,
                "amount": base_amount,
                "period": period,
            }
        )
        payment_counter += 1

        # payment 2
        rows.append(
            {
                "company_id": company_id,
                "payment_id": f"PAY-{payment_counter}",
                "vendor_id": vendor_id,
                "payment_date": period_date,
                "amount": base_amount,
                "period": period,
            }
        )
        payment_counter += 1

        # payment 3 – exact duplicate of payment 2
        rows.append(
            {
                "company_id": company_id,
                "payment_id": f"PAY-{payment_counter}",
                "vendor_id": vendor_id,
                "payment_date": period_date,
                "amount": base_amount,
                "period": period,
            }
        )
        payment_counter += 1

    ledger = pd.DataFrame(rows)
    return ledger
