from typing import TypedDict, List, Dict, Any, Tuple


ALL_COMPANY_IDS = ["CLOUDCO", "CHURNCO", "GLOBEX"]
ALL_USER_IDS = ["user-123", "user-456", "user-789"]


class ZavvisState(TypedDict, total=False):
    # Global context
    company_id: str

    # Detect parameters
    metric_keys: List[str]          # e.g. ["ar_balance", "ap_balance"]
    period_range: Tuple[str, str]   # e.g. ("2025-01", "2025-12")
    min_abs: float                  # $ threshold
    min_pct: float                  # % threshold

    # Detect output
    anomaly_events: List[Dict[str, Any]]  # list of anomaly rows

    # Explain + Conversation
    rca_results: List[Dict[str, Any]]     # per-anomaly RCA objects
    messages: List[Dict[str, Any]]        # optional: extra chat history
    feedback_flags: Dict[str, Any]        # anomaly_id -> feedback/meta

    # Recommend output
    recommendations: List[Dict[str, Any]]  # measures / actions


class DetectState(TypedDict, total=False):
    company_id: str
    metric_keys: List[str]

    anomaly_events: List[Dict[str, Any]]
    state_memory_events: List[Dict[str, Any]]  # Contextual historical baselines

    # optional LLM summary of revenue anomalies
    revenue_summary: str


class ExplainState(TypedDict, total=False):
    # Global context
    company_id: str

    # Input
    anomaly_ids: List[str]                 # event_keys to explain

    # Loaded anomalies
    events: List[Dict[str, Any]]          # rows from ANOMALIES_TABLE

    # Evidence and RCA
    evidence: List[Dict[str, Any]]        # per-event ledger slices
    explanation_rows: List[Dict[str, Any]]  # LLM synthesized rows for RCA table
    builder_explanation_rows: List[Dict[str, Any]]  # Deterministic pre-LLM rows

    # LLM summary
    rca_summary: str


class ConversationState(TypedDict, total=False):
    zavvis: ZavvisState                    # shared application state
    messages: List[Dict[str, Any]]         # [{"role": "...", "content": "..."}]
    last_intent: str
    slots: Dict[str, Any]
    selected_event_key: str | None


class RecommendState(TypedDict, total=False):
    # This is what the ReAct subgraph sees
    messages: List[Any]
    company_id: str
    selected_event_key: str
    rca_results: List[Dict[str, Any]]
    anomaly_events: List[Dict[str, Any]]
    recommendations: List[Dict[str, Any]]  # MVP JSON output array


class PresentState(TypedDict, total=False):
    company_id: str
    selected_event_key: str

    # From Detect
    anomaly_events: List[Dict[str, Any]]

    # From Explain
    rca_results: List[Dict[str, Any]]

    # From Recommend
    recommendations: List[Dict[str, Any]]

    # Output
    html_report: str
    detect_insights: str
from typing import TypedDict, List, Dict, Any, Literal

class FeedbackItem(TypedDict, total=False):
    company_id: str
    event_key: str  # anomaly key
    target_type: Literal["explanation", "recommendation", "present"]
    target_id: str  # explanation_id, measure_id, etc.
    rating: Literal["up", "down", "neutral"]
    comment: str
    edited_payload: Dict[str, Any]  # optional: edited measure/narrative

class FeedbackState(TypedDict, total=False):
    company_id: str
    event_key: str
    feedback_items: List[FeedbackItem]
    messages: List[Any]
