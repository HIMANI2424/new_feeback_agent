# app/src/tools/detect_rules_b_posting.py

from __future__ import annotations

from typing import List, Dict, Any
import pandas as pd

from app.src.tools.posting_ledger import build_posting_ledger_for_company
from app.src.tools.anomalies_store import append_anomalies
import pandas as pd




def detect_backdated_posting(
    posting_ledger: pd.DataFrame,
    company_id: str,
    min_lag_days: int = 30,
) -> List[Dict[str, Any]]:
    """
    B3 BACKDATEDPOSTING: Entry posted far after its effective date. [file:2]

    Detection logic:
        posting_date - txn_date >= min_lag_days

    Grain:
        company_id, transaction_id

    Ledger signals:
        created_at, txn_date, posting_date

    QuickBooks objects:
        JournalEntry, Bill, Invoice
    """

    if posting_ledger.empty:
        return []

    df = posting_ledger.copy()
    df = df.loc[df["company_id"] == company_id].copy()

    # Require both dates to be present.
    df = df[df["txn_date"].notna() & df["posting_date"].notna()].copy()
    if df.empty:
        return []

    df["lag_days"] = (df["posting_date"] - df["txn_date"]).dt.days

    # Filter by threshold.
    df = df[df["lag_days"] >= min_lag_days].copy()
    if df.empty:
        return []

    # Period: year-month of posting_date (align with your anomalies schema).
    df["period"] = df["posting_date"].dt.strftime("%Y-%m")

    events: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        lag = int(row["lag_days"])
        if lag >= 90:
            severity = "high"
        elif lag >= 60:
            severity = "medium"
        else:
            severity = "low"

        details = (
            f"Transaction {row['transaction_id']} ({row.get('txn_type', 'unknown')}) "
            f"posted {lag} days after transaction date; "
            f"txn_date={row['txn_date'].date()} posting_date={row['posting_date'].date()}."
        )

        event: Dict[str, Any] = {
            "rule_id": "BACKDATEDPOSTING",
            "class": "B",
            "domain": "posting",
            "company_id": row["company_id"],
            "period": row["period"],
            "transaction_id": row["transaction_id"],
            "txn_type": row.get("txn_type", None),
            "lag_days": lag,
            "severity": severity,
            "details": details,
        }

        events.append(event)

    return events


def run_backdated_posting_for_company(
    company_id: str,
    journal_entries: pd.DataFrame,
    bills: pd.DataFrame,
    invoices: pd.DataFrame,
    min_lag_days: int = 30,
) -> List[Dict[str, Any]]:
    """
    Convenience wrapper: build posting ledger, run B3, append anomalies, and
    return the event list. This is handy for notebook testing or for use
    inside a LangGraph node. [file:2]
    """

    posting_ledger = build_posting_ledger_for_company(
        company_id=company_id,
        journal_entries=journal_entries,
        bills=bills,
        invoices=invoices,
    )

    events = detect_backdated_posting(
        posting_ledger=posting_ledger,
        company_id=company_id,
        min_lag_days=min_lag_days,
    )

    if events:
        append_anomalies(events)

    return events

# B4 Anomalies 

def detect_late_posting(
    posting_ledger: pd.DataFrame,
    company_id: str,
    close_calendar: pd.DataFrame,
    min_grace_days: int = 0,
) -> List[Dict[str, Any]]:
    """
    B4 LATE_POSTING: Transactions posted after the close window. [file:2]

    Detection logic:
        posting_date > close_date + min_grace_days
    Grain:
        (company_id, transaction_id)
    Metric inputs:
        late_posting_count (aggregated elsewhere)
    Ledger signals:
        close_calendar, posting timestamps
    """

    if posting_ledger.empty or close_calendar.empty:
        return []

    df = posting_ledger.copy()
    df = df.loc[df["company_id"] == company_id].copy()
    if df.empty:
        return []

    # Close calendar expected columns: company_id, period, close_date
    cal = close_calendar.loc[close_calendar["company_id"] == company_id].copy()
    if cal.empty:
        return []

    cal["close_date"] = pd.to_datetime(cal["close_date"], errors="coerce")
    df["posting_date"] = pd.to_datetime(df["posting_date"], errors="coerce")

    # Derive period from txn_date or posting_date (align with your schema).
    if "txn_date" in df.columns:
        df["period"] = pd.to_datetime(df["txn_date"], errors="coerce").dt.strftime("%Y-%m")
    else:
        df["period"] = df["posting_date"].dt.strftime("%Y-%m")

    # Join to close calendar on period.
    merged = df.merge(
        cal[["period", "close_date"]],
        on="period",
        how="left",
        suffixes=("", "_close"),
    )
    merged = merged.dropna(subset=["close_date", "posting_date"]).copy()
    if merged.empty:
        return []

    merged["allowed_posting_date"] = merged["close_date"] + pd.to_timedelta(
        min_grace_days, unit="D"
    )
    merged["days_after_close"] = (merged["posting_date"] - merged["allowed_posting_date"]).dt.days

    # Late = posting after close + grace.
    late = merged[merged["days_after_close"] > 0].copy()
    if late.empty:
        return []

    events: List[Dict[str, Any]] = []
    for _, row in late.iterrows():
        days_late = int(row["days_after_close"])
        if days_late >= 30:
            severity = "high"
        elif days_late >= 7:
            severity = "medium"
        else:
            severity = "low"

        events.append(
            {
                "rule_id": "LATEPOSTING",
                "company_id": row["company_id"],
                "period": row["period"],
                "transaction_id": row["transaction_id"],
                "txn_type": row.get("txn_type", None),
                "days_after_close": days_late,
                "severity": severity,
                "details": (
                    f"Transaction {row['transaction_id']} ({row.get('txn_type','unknown')}) "
                    f"posted {days_late} days after close window; "
                    f"posting_date={row['posting_date'].date()} "
                    f"close_date={row['close_date'].date()} "
                    f"(grace={min_grace_days} days)."
                ),
            }
        )

    return events



def detect_abnormal_posting_time(
    posting_ledger: pd.DataFrame,
    company_id: str,
    min_total_posts_per_user: int = 20,
    rare_fraction_threshold: float = 0.10,
) -> List[Dict[str, Any]]:
    """
    B5 ABNORMAL_POSTING_TIME: Unusual activity outside a user's historical time bands. [file:2]

    Business meaning:
        For each user, find (weekday, hour) bands that are rarely used in their own history,
        and flag days where they post in those rare bands.

    Grain:
        (company_id, user_id, date)

    Detection logic:
        - Build posting_time_distribution per (user_id, weekday, hour).
        - For each user, compute fraction of postings in each band.
        - Bands with frac <= rare_fraction_threshold are "rare".
        - Any postings in rare bands generate an anomaly per (user_id, date).

    Ledger signals:
        created_at, user_id
    """

    if posting_ledger.empty:
        return []

    df = posting_ledger.copy()
    df = df[df["company_id"] == company_id].copy()
    if df.empty or "created_at" not in df.columns or "user_id" not in df.columns:
        return []

    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df[df["created_at"].notna()].copy()
    if df.empty:
        return []

    df["weekday"] = df["created_at"].dt.weekday   # 0=Mon, 6=Sun
    df["hour"] = df["created_at"].dt.hour
    df["date"] = df["created_at"].dt.date
    df["period"] = df["created_at"].dt.strftime("%Y-%m")

    # Only consider users with enough total postings.
    user_counts = df.groupby("user_id").size().reset_index(name="total_cnt")
    user_counts = user_counts[user_counts["total_cnt"] >= min_total_posts_per_user]
    df = df.merge(user_counts, on="user_id", how="inner")
    if df.empty:
        return []

    # posting_time_distribution: count per (user_id, weekday, hour)
    dist = (
        df.groupby(["user_id", "weekday", "hour"])
        .size()
        .reset_index(name="cnt")
    )
    dist = dist.merge(
        user_counts[["user_id", "total_cnt"]],
        on="user_id",
        how="left",
    )
    dist["frac"] = dist["cnt"] / dist["total_cnt"]

    # Rare time bands for each user.
    rare = dist[dist["frac"] <= rare_fraction_threshold].copy()
    if rare.empty:
        return []

    # Join rare bands back to postings.
    df_rare = df.merge(
        rare[["user_id", "weekday", "hour", "frac"]],
        on=["user_id", "weekday", "hour"],
        how="inner",
    )
    if df_rare.empty:
        return []

    events: List[Dict[str, Any]] = []
    for (user_id, date), sub in df_rare.groupby(["user_id", "date"]):
        cnt = len(sub)

        if cnt >= 20:
            severity = "high"
        elif cnt >= 10:
            severity = "medium"
        else:
            severity = "low"

        bands = sorted(
            {(int(r["weekday"]), int(r["hour"])) for _, r in sub[["weekday", "hour"]].iterrows()}
        )
        min_frac = float(sub["frac"].min())

        events.append(
            {
                "rule_id": "ABNORMALPOSTINGTIME",
                "company_id": company_id,
                "period": sub["period"].iloc[0],
                "user_id": user_id,
                "date": str(date),
                "severity": severity,
                "count": cnt,
                "details": (
                    f"{cnt} postings for {user_id} on {date} in rare time bands "
                    f"{bands} (min share in history={min_frac:.2f})."
                ),
            }
        )

    return events
