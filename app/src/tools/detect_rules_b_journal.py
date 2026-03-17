# app/src/tools/detect_rules_b_journal.py

from typing import List, Dict, Any
import pandas as pd


def detect_journal_entry_spike_demo(
    je_counts: pd.DataFrame,
    company_id: str,
) -> List[Dict[str, Any]]:
    """
    B6 demo: flag the latest period as a spike whenever we have >= 2 periods.
    je_counts columns: company_id, period, je_count
    """
    df = je_counts[je_counts["company_id"] == company_id].copy()
    if len(df) < 2:
        return []

    df = df.sort_values("period")
    hist = df.iloc[:-1]
    recent = df.iloc[-1]

    hist_mean = hist["je_count"].mean()
    recent_total = recent["je_count"]

    events: List[Dict[str, Any]] = [
        {
            "company_id": company_id,
            "metric_id": "journalentrycount",
            "period": recent["period"],
            "entity_type": "overall",
            "entity_id": company_id,
            "domain": "posting",
            "class": "B",
            "rule_id": "JOURNAL_ENTRY_SPIKE",
            "baseline_period": None,
            "baseline_value": float(hist_mean),
            "current_value": float(recent_total),
            "delta_abs": float(recent_total - hist_mean),
            "delta_pct": float(recent_total / hist_mean - 1.0) if hist_mean > 0 else 0.0,
            "materiality_score": float(recent_total / hist_mean) if hist_mean > 0 else 0.0,
            "created_at": pd.Timestamp.utcnow(),
            "extra_json": {},
        }
    ]
    return events

# B7 demo: EXCESSIVERECLASS


def detect_excessive_reclass_demo_company(
    je_df: pd.DataFrame,
    company_id: str,
) -> List[Dict[str, Any]]:
    """
    B7 demo: EXCESSIVERECLASS at company level.

    Since tiny JEs have no account / reclass flags, treat all JEs
    as 'reclass' and emit one company-level anomaly whenever
    there is at least 1 JE.
    """
    df = je_df[je_df["company_id"] == company_id].copy()
    if df.empty:
        return []

    total_count = len(df)

    return [
        {
            "company_id": company_id,
            "metric_id": "reclasscount",
            "period": df["posting_date"].max(),  # latest date as pseudo-period
            "entity_type": "overall",
            "entity_id": company_id,
            "domain": "posting",
            "class": "B",
            "rule_id": "EXCESSIVERECLASS",
            "baseline_period": None,
            "baseline_value": None,
            "current_value": float(total_count),
            "delta_abs": None,
            "delta_pct": 1.0,
            "materiality_score": 1.0,
            "created_at": pd.Timestamp.utcnow(),
            "extra_json": {},
        }
    ]

#B8- Demoo 



def detect_unusual_adjustment_freq_demo(
    adj_counts: pd.DataFrame,
    company_id: str,
) -> List[Dict[str, Any]]:
    """
    B8 demo: UNUSUALADJUSTMENTFREQ at company level.

    adj_counts columns:
        company_id, period, adj_count

    Emits one event on the latest period if we have >= 2 periods.
    """
    df = adj_counts[adj_counts["company_id"] == company_id].copy()
    if len(df) < 2:
        return []

    df = df.sort_values("period")
    hist = df.iloc[:-1]
    recent = df.iloc[-1]

    hist_mean = hist["adj_count"].mean()
    recent_total = recent["adj_count"]

    events: List[Dict[str, Any]] = [
        {
            "company_id": company_id,
            "metric_id": "adjustmentfrequency",
            "period": recent["period"],
            "entity_type": "overall",
            "entity_id": company_id,
            "domain": "posting",
            "class": "B",
            "rule_id": "UNUSUALADJUSTMENTFREQ",
            "baseline_period": None,
            "baseline_value": float(hist_mean),
            "current_value": float(recent_total),
            "delta_abs": float(recent_total - hist_mean),
            "delta_pct": float(recent_total / hist_mean - 1.0)
            if hist_mean > 0
            else 0.0,
            "materiality_score": float(recent_total / hist_mean)
            if hist_mean > 0
            else 0.0,
            "created_at": pd.Timestamp.utcnow(),
            "extra_json": {},
        }
    ]
    return events