from typing import List, Dict, Any
import pandas as pd


def detect_incorrect_account_mapping_demo(
    df: pd.DataFrame,
    company_id: str,
) -> List[Dict[str, Any]]:
    """
    B12: INCORRECT_ACCOUNT_MAPPING demo.

    Assumptions:
      - df has columns: company_id, run_id, source_system, source_account, target_account
      - Same source_account should map to exactly one target_account across runs.
      - If a source_account maps to >1 targets, flag it.
    """
    df = df[df["company_id"] == company_id].copy()
    if df.empty:
        return []

    events: List[Dict[str, Any]] = []

    grp = (
        df.groupby("source_account")["target_account"]
        .nunique()
        .reset_index(name="target_count")
    )

    inconsistent_sources = grp[grp["target_count"] > 1]["source_account"].tolist()
    if not inconsistent_sources:
        return events

    for src in inconsistent_sources:
        rows = df[df["source_account"] == src]
        targets = sorted(rows["target_account"].unique().tolist())
        runs = sorted(rows["run_id"].unique().tolist())

        events.append(
            {
                "company_id": company_id,
                "entity_type": "account",
                "entity_id": src,
                "metric_id": "mappingconsistencymetrics",
                "rule_id": "INCORRECT_ACCOUNT_MAPPING",
                "period": None,
                "current_value": len(targets),
                "baseline_value": 1,
                "delta_abs": len(targets) - 1,
                "delta_pct": None,
                "materiality_score": float(len(targets)),
                "created_at": pd.Timestamp.utcnow(),
                "extra_json": {"target_accounts": targets, "runs": runs},
            }
        )

    return events
