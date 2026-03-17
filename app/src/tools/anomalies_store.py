from __future__ import annotations

from typing import List, Dict, Any
from datetime import datetime

import pandas as pd


ANOMALIES_TABLE = pd.DataFrame(
    columns=[
        "company_id",
        "metric_id",
        "period",
        "entity_type",
        "entity_id",
        "domain",
        "class",
        "rule_id",
        "baseline_period",
        "baseline_value",
        "current_value",
        "variance_abs",
        "variance_pct",
        "severity",
        "create_date",
        "event_key",
    ]
)

def append_anomalies(events: List[Dict[str, Any]]) -> None:
    """
    Append anomaly rows (already normalized or close to schema)
    into the global ANOMALIES_TABLE.
    """
    if not events:
        return

    global ANOMALIES_TABLE

    df_new = pd.DataFrame(events)

    # If table is empty (no columns yet), just take df_new's schema
    if ANOMALIES_TABLE.empty or len(ANOMALIES_TABLE.columns) == 0:
        ANOMALIES_TABLE = df_new.reset_index(drop=True)
        return

    # ensure all expected columns exist on new rows
    for col in ANOMALIES_TABLE.columns:
        if col not in df_new.columns:
            df_new[col] = pd.NA

    # keep only known columns, in order
    df_new = df_new[ANOMALIES_TABLE.columns]

    ANOMALIES_TABLE = pd.concat(
        [ANOMALIES_TABLE, df_new],
        ignore_index=True,
        copy=False,
    )
    if not ANOMALIES_TABLE.empty and "event_key" in ANOMALIES_TABLE.columns:
        ANOMALIES_TABLE.drop_duplicates(subset=["event_key"], keep="last", inplace=True)
        ANOMALIES_TABLE.reset_index(drop=True, inplace=True)

def _now_iso() -> str:
    """Timestamp helper for anomaly rows."""
    return datetime.utcnow().isoformat()


def _make_event_key(company_id: str, rule_id: str, period: str | None, entity_id: str) -> str:
    """Deterministic event key for de‑dupe / joins."""
    return f"{company_id}|{rule_id}|{period or ''}|{entity_id}"


def normalize_events(
    raw_events: List[Dict[str, Any]],
    *,
    domain: str,
    klass: str,
    metric_id_default: str,
    entity_type_default: str,
) -> List[Dict[str, Any]]:
    """
    Convert rule‑specific event dicts into the standard anomalies_store schema.
    """
    normalized: List[Dict[str, Any]] = []

    for e in raw_events:
        company_id = e["company_id"]
        rule_id = e["rule_id"]
        period = e.get("period")

        entity_id = (
            e.get("entity_id")
            or e.get("vendor_id")
            or e.get("customer_id")
            or e.get("payment_id")
            or company_id
        )

        metric_id = e.get("metric_id") or e.get("metric_key") or metric_id_default

        row = {
            "company_id": company_id,
            "metric_id": metric_id,
            "period": period,
            "entity_type": e.get("entity_type", entity_type_default),
            "entity_id": entity_id,
            "domain": domain,
            "class": klass,
            "rule_id": rule_id,
            "baseline_period": e.get("baseline_period"),
            "baseline_value": e.get("baseline_value"),
            "current_value": e.get("current_value"),
            "variance_abs": e.get("variance_abs"),
            "variance_pct": e.get("variance_pct"),
            "severity": e.get("severity", "medium"),
            "create_date": _now_iso(),
            "event_key": _make_event_key(company_id, rule_id, period, str(entity_id)),
        }
        normalized.append(row)

    return normalized


def fetch_events_by_ids(company_id: str, anomaly_ids: List[str]) -> List[Dict[str, Any]]:
    """
    anomaly_ids are *composite* event_key strings like
    'CLOUDCO|REVCUSTOMERDROP|2023-09|ACME'.
    """
    df = ANOMALIES_TABLE
    mask = (df["company_id"] == company_id) & df["event_key"].isin(anomaly_ids)
    return df.loc[mask].to_dict(orient="records")


def get_recent_anomalies(company_id: str, n: int = 10) -> List[Dict[str, Any]]:
    """
    Returns the most recent `n` anomalies for the given company from the in-memory store,
    sorted by create_date descending. Used as a fallback when live detection finds nothing.
    """
    df = ANOMALIES_TABLE
    if df.empty:
        return []
    mask = df["company_id"] == company_id
    company_df = df.loc[mask].copy()
    if company_df.empty:
        return []
    if "create_date" in company_df.columns:
        company_df = company_df.sort_values("create_date", ascending=False)
    return company_df.head(n).to_dict(orient="records")
