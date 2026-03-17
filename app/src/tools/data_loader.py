from pathlib import Path
from functools import lru_cache
import pandas as pd
import dotenv
import os
import httpx



# Adjust this depending on your actual depth:
# If file path is .../langgraph/app/src/tools/data_loader.py  -> parents[3] is repo root
# If file path is .../langgraph/app/tools/data_loader.py      -> parents[2] is repo root
ROOT: Path = Path(__file__).resolve().parents[3]

DATA_DIR: Path = ROOT / "data"

dotenv.load_dotenv()
AGENT_API_KEY = "agent-key"
print(AGENT_API_KEY)
BACKEND_URL = "https://zavviscorebackend-dcfpd3fudvgud0fz.westus-01.azurewebsites.net"

def _csv(name: str) -> Path:
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    return path

METRIC_MART_ENDPOINT = "/api/v1/data/gold/metric-mart"

def load_metric_mart(
    user_id: str = "quickbooks",
    company_id: str = "demo_company",
    start_date: str = "2023-01-01",
    end_date: str = "2026-12-31",
) -> pd.DataFrame:
    """
    Fetch metric mart data from the backend Databricks gold layer.

    Args:
        user_id: Data source identifier (default: "quickbooks")
        company_id: Company identifier (default: "demo_company")
        start_date: Start date filter in YYYY-MM-DD format
        end_date: End date filter in YYYY-MM-DD format

    Returns:
        DataFrame with metric mart records

    Raises:
        RuntimeError: On API or network errors
    """
    if not AGENT_API_KEY:
        raise RuntimeError("AGENT_API_KEY is not configured")

    url = f"{BACKEND_URL}{METRIC_MART_ENDPOINT}"
    print(url)
    print(AGENT_API_KEY)
    headers = {"X-API-Key": AGENT_API_KEY}
    payload = {
        "user_id": "quickbooks",
        "company_id": company_id,
        "start_date": start_date,
        "end_date": end_date,
    }

    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()

            data = response.json()
            records = data.get("data", [])
            df_api = pd.DataFrame(records)

    except httpx.HTTPStatusError as e:
        print(f"Backend API HTTP error {e.response.status_code}, continuing with local CSV only.")
        df_api = pd.DataFrame()
    except Exception as e:
        print(f"Backend API connection error: {e}, continuing with local CSV only.")
        df_api = pd.DataFrame()
        
    try:
        df_local_demo = pd.read_csv(_csv("metric_mart_demo.csv"))
    except FileNotFoundError:
        df_local_demo = pd.DataFrame()

    try:
        df_local_data = pd.read_csv(_csv("metric_mart_data.csv"))
    except FileNotFoundError:
        df_local_data = pd.DataFrame()
        
    # Return Union
    res = pd.concat([df_api, df_local_demo, df_local_data], ignore_index=True)
    res = res.drop_duplicates()
    return res
@lru_cache(maxsize=None)
def load_invoices() -> pd.DataFrame:
    return pd.read_csv(_csv("invoices_tiny.csv"))


@lru_cache(maxsize=None)
def load_bills() -> pd.DataFrame:
    return pd.read_csv(_csv("bills_tiny.csv"))


@lru_cache(maxsize=None)
def load_vendors() -> pd.DataFrame:
    return pd.read_csv(_csv("vendors_tiny.csv"))


@lru_cache(maxsize=None)
def load_payments() -> pd.DataFrame:
    return pd.read_csv(_csv("payments_tiny.csv"))


@lru_cache(maxsize=None)
def load_journal_entries() -> pd.DataFrame:
    return pd.read_csv(_csv("journal_entries_tiny.csv"))


@lru_cache(maxsize=None)
def load_gl_entries() -> pd.DataFrame:
    return pd.read_csv(_csv("gl_entries_tiny.csv"))


@lru_cache(maxsize=None)
def load_account_mapping_runs() -> pd.DataFrame:
    return pd.read_csv(_csv("account_mapping_runs_tiny.csv"))
