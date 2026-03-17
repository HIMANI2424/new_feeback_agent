from typing import List, Dict, Any
import os

from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.tools import tool

from app.src.core.state import FeedbackItem


# -----------------------------
# Load Environment Variables
# -----------------------------
from dotenv import load_dotenv
from pathlib import Path

env_path = Path(__file__).resolve().parents[3] / ".env"
load_dotenv(dotenv_path=env_path, override=True)


# -----------------------------
# LLM Setup
# -----------------------------
def get_default_llm() -> AzureChatOpenAI:
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
    deployment = os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME", "gpt-4o-mini")

    return AzureChatOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
        azure_deployment=deployment,
    )


_llm = get_default_llm()


def llm(messages: List[Dict[str, Any]]) -> str:
    resp = _llm.invoke(messages)
    return resp.content


def llm_with_tools(
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
):
    """
    LangChain ChatModel wrapper.
    - messages: list of dicts with role/content
    - tools: OpenAI-style tool list (with type/function)
    - returns: AIMessage
    """
    resp = _llm.invoke(messages, tools=tools)
    return resp


# -----------------------------
# ID Extraction Logic
# -----------------------------
ALL_COMPANY_IDS = ["CLOUDCO", "CHURNCO", "GLOBEX"]


def match_id_case_insensitive(candidates: List[str], text: str):
    text_lower = text.lower()
    for cid in candidates:
        if cid.lower() in text_lower:
            return cid
    return None


def extract_company_id(prompt: str):
    """
    Extracts company_id from a natural language prompt.
    Matching is case-insensitive against known IDs.
    If a value is not present, returns None.
    """
    company_id = match_id_case_insensitive(ALL_COMPANY_IDS, prompt)
    return company_id


@tool
def extract_context(prompt: str) -> dict:
    """
    Extracts company_id from a natural language prompt.
    Matching is case-insensitive against known IDs.
    If missing, returns nulls.
    """
    company_id = extract_company_id(prompt)
    return {
        "company_id": company_id,
    }


# -----------------------------
# RCA + Controls
# -----------------------------
def _get_rca_for_event(
    event_key: str,
    rca_results: List[Dict[str, Any]]
) -> Dict[str, Any] | None:
    return next((r for r in rca_results if r.get("event_key") == event_key), None)


@tool
def suggest_controls(
    event_key: str,
    rca_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Given an anomaly event_key and RCA results, return control measures.
    """
    rca = _get_rca_for_event(event_key, rca_results)

    measures: List[Dict[str, Any]] = []

    # Always emit at least one measure for a revenue-drop anomaly
    measures.append({
        "measure_id": "customer_engagement_plan",
        "label": "Launch focused engagement plan for this customer",
        "owner": "Sales Lead",
        "impact": "medium",
        "effort": "medium",
        "category": "business_action",
        "reason": "Revenue has dropped significantly for this customer.",
    })

    if rca:
        rows = rca.get("rows", [])
        if any(
            "invoice" in str(r.get("driver_dimension", "")).lower()
            or "invoice" in str(r.get("driver_key", "")).lower()
            for r in rows
        ):
            measures.append({
                "measure_id": "invoice_review_process",
                "label": "Introduce monthly review of large customer invoices",
                "owner": "AP Manager",
                "impact": "high",
                "effort": "low",
                "category": "process_control",
                "reason": "Key invoices are driving the revenue drop.",
            })

    return measures


@tool
def suggest_business_actions(
    event_key: str,
    company_id: str,
    rca_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Given an anomaly and company, propose concrete follow-up actions.
    """
    actions: List[Dict[str, Any]] = [
        {
            "action_id": "review_top_invoices",
            "label": "Review top 10 invoices contributing to this anomaly",
            "owner": "Controller",
            "due_in_days": 7,
            "company_id": company_id,
        },
        {
            "action_id": "meet_customer",
            "label": "Meet with the customer to understand volume decline",
            "owner": "Account Manager",
            "due_in_days": 14,
            "company_id": company_id,
        },
    ]
    return actions


# -----------------------------
# Feedback Tools
# -----------------------------
@tool("store_feedback", return_direct=False)
def store_feedback_tool(item: FeedbackItem) -> str:
    """
    Store a single feedback record in the feedback store.
    """
    return "Feedback stored"


@tool("get_feedback_summary", return_direct=False)
def get_feedback_summary_tool(
    event_key: str,
    company_id: str
) -> str:
    """
    Return a short text summary of past feedback for this event/company.
    """
    return "Summary: 5 upvotes, 1 downvote, users asked for more detail on RCA."


@tool("set_user_alert", return_direct=False)
def set_user_alert_tool(
    company_id: str,
    event_key: str,
    threshold: float,
    condition: str = "above"
) -> str:
    """
    Set an alert for a specific anomaly event (e.g. "Only show if above $X").
    """
    return f"Alert mapped for {company_id} on {event_key} when metric goes {condition} {threshold}."


@tool("suppress_anomaly", return_direct=False)
def suppress_anomaly_tool(
    company_id: str,
    event_key: str,
    duration: str
) -> str:
    """
    Suppress an anomaly event for a specific duration (e.g., 'Q4', '1 month', 'forever').
    """
    return f"Anomaly {event_key} for {company_id} suppressed for {duration}."