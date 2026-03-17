import pandas as pd
from typing import List, Dict, Any


ROOT_CAUSE_TABLE = pd.DataFrame()


def append_root_cause_rows(
    company_id: str,
    rows: List[Dict[str, Any]],
    rca_summary: str | None = None,
) -> None:
    """
    Append RCA rows into the global ROOT_CAUSE_TABLE.
    - Adds company_id.
    - Optionally adds an rca_summary column (same for all rows in this batch).
    """
    global ROOT_CAUSE_TABLE

    if not rows:
        return

    df_new = pd.DataFrame(rows)
    df_new["company_id"] = company_id
    if rca_summary is not None:
        df_new["rca_summary"] = rca_summary

    if ROOT_CAUSE_TABLE.empty:
        ROOT_CAUSE_TABLE = df_new.reset_index(drop=True)
    else:
        ROOT_CAUSE_TABLE = pd.concat(
            [ROOT_CAUSE_TABLE, df_new],
            ignore_index=True,
        )
