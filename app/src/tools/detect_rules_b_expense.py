from typing import List, Dict, Any
import pandas as pd


def detect_expense_wrong_account_demo(
    df: pd.DataFrame,
    company_id: str,
) -> List[Dict[str, Any]]:
    """
    B11: EXPENSE_WRONG_ACCOUNT demo.

    Assumptions:
      - df has columns: company_id, gl_entry_id, vendor_id, account_id, txn_date, amount
      - "Main" account per vendor is the account_id they use most often.
      - Any other account_id for that vendor is flagged as wrong-account.
    """
    df = df[df["company_id"] == company_id].copy()
    if df.empty:
        return []

    events: List[Dict[str, Any]] = []

    # Count entries per (vendor, account)
    hist = (
        df.groupby(["vendor_id", "account_id"])
        .size()
        .reset_index(name="count")
    )

    # main account per vendor = account with max count
    main_map = (
        hist.sort_values(["vendor_id", "count"], ascending=[True, False])
        .drop_duplicates(subset=["vendor_id"])
        .set_index("vendor_id")["account_id"]
    )

    for _, row in df.iterrows():
        vend = row["vendor_id"]
        acct = row["account_id"]
        if vend not in main_map:
            continue

        main_acct = main_map[vend]
        if acct != main_acct:
            period = pd.to_datetime(row["txn_date"]).strftime("%Y-%m")

            events.append(
                {
                    "company_id": company_id,
                    "entity_type": "transaction",
                    "entity_id": row["gl_entry_id"],
                    "metric_id": "vendoraccountdistribution",
                    "rule_id": "EXPENSE_WRONG_ACCOUNT",
                    "period": period,
                    "current_value": 1.0,
                    "baseline_value": None,
                    "delta_abs": None,
                    "delta_pct": None,
                    "materiality_score": float(abs(row.get("amount", 0.0))),
                    "created_at": pd.Timestamp.utcnow(),
                    "extra_json": {
                        "vendor_id": vend,
                        "account_id": acct,
                        "expected_account_id": main_acct,
                    },
                }
            )

    return events
