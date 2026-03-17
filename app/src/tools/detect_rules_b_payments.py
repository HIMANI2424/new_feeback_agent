from typing import List, Dict, Any
import pandas as pd

from app.src.tools.ledger_demo import build_demo_payments_ledger
from app.src.tools.anomaly_build import build_anomaly_row_b


def detect_duplicate_payment_exact(
    payments: pd.DataFrame,
    company_id: str,
    min_amount: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    B1: DUPLICATEPAYMENTEXACT
    Same vendor + same amount + same date.

    payments dataframe must have at least:
      - company_id
      - payment_id
      - vendor_id
      - payment_date (datetime or string parseable)
      - amount

    Detection grain: (company_id, payment_id) => one event per duplicate row.
    """

    df = payments[payments["company_id"] == company_id].copy()
    if df.empty:
        return []

    df["payment_date"] = pd.to_datetime(df["payment_date"])

    # ignore tiny amounts if desired
    df = df[df["amount"] >= min_amount]

    groups = df.groupby(["vendor_id", "payment_date", "amount"], dropna=False)

    events: List[Dict[str, Any]] = []

    for (vendor_id, pay_date, amount), g in groups:
        if len(g) <= 1:
            continue  # only duplicates

        original = g.iloc[0]
        duplicates = g.iloc[1:]

        for _, row in duplicates.iterrows():
            ev = build_anomaly_row_b(
                company_id=company_id,
                metric_domain="payments",
                metric_id="paymentevents",
                period=str(row.get("period", pay_date.strftime("%Y-%m"))),
                entity_type="payment",
                entity_id=str(row["payment_id"]),
                rule_id="DUPLICATEPAYMENTEXACT",
                severity="high",
                details=(
                    f"Exact duplicate payment for vendor={vendor_id}, "
                    f"amount={float(amount):.2f}, date={pay_date.date()}, "
                    f"original={original['payment_id']}"
                ),
                baseline_value=None,
                current_value=float(amount),
            )
            # keep vendor/payment metadata on the event for Explain
            ev["vendor_id"] = vendor_id
            ev["payment_date"] = pay_date
            ev["amount"] = float(amount)
            ev["original_payment_id"] = original["payment_id"]
            events.append(ev)

    return events


def detect_duplicate_payment_near_match(
    mart: pd.DataFrame,
    company_id: str,
    metric_key: str = "paymentsimilarityindex",  # match metric_mart_demo
    min_jump_abs: float = 0.3,
    min_jump_pct: float = 3.0,
    min_baseline_points: int = 3,
) -> List[Dict[str, Any]]:
    """
    B2: DUPLICATEPAYMENTNEARMATCH
    Detect any period where payment similarity index spikes vs its own baseline.

    Metric mart input: paymentsimilarityindex (overall).
    Detection grain: company_id, period.
    """

    df = mart[
        (mart["company_id"] == company_id)
        & (mart["metric_key"] == metric_key)
    ].copy()

    if len(df) < min_baseline_points + 1:
        return []

    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values("period_date").reset_index(drop=True)

    events: List[Dict[str, Any]] = []

    for i in range(min_baseline_points, len(df)):
        baseline_slice = df.iloc[:i]
        recent_row = df.iloc[i : i + 1]

        baseline = float(baseline_slice["value"].mean())
        recent = float(recent_row["value"].iloc[0])

        if baseline <= 0:
            continue

        abs_jump = recent - baseline
        pct_multiple = recent / baseline

        if abs_jump < min_jump_abs or pct_multiple < min_jump_pct:
            continue

        last_row = recent_row.iloc[0]

        ev = build_anomaly_row_b(
            company_id=company_id,
            metric_domain="payments",
            metric_id=metric_key,
            period=str(last_row["period"]),
            entity_type="overall",
            entity_id=company_id,
            rule_id="DUPLICATEPAYMENTNEARMATCH",
            severity="high" if pct_multiple >= 5.0 else "medium",
            details=(
                f"Payment similarity index spike in {last_row['period']}: "
                f"baseline={baseline:.2f}, recent={recent:.2f}, "
                f"Δ={abs_jump:.2f}, ×{pct_multiple:.2f}"
            ),
            baseline_value=baseline,
            current_value=recent,
        )
        ev["baseline_similarity"] = baseline
        ev["recent_similarity"] = recent
        ev["variance_abs"] = abs_jump
        ev["variance_multiple"] = pct_multiple
        events.append(ev)

    return events


def build_demo_and_detect(company_id: str = "CLOUDCO"):
    """
    Convenience helper: build demo payments ledger and run exact-duplicate detection.
    """
    payments_ledger = build_demo_payments_ledger(company_id)
    events = detect_duplicate_payment_exact(
        payments_ledger,
        company_id=company_id,
        min_amount=0.0,
    )
    return payments_ledger, events
