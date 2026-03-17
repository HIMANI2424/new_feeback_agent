from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, TypedDict
import re
import uuid

from langchain_core.tools import tool
from langgraph.graph import END, StateGraph


FeedbackRating = Literal["up", "down", "neutral"]
FeedbackReasonCode = Literal[
    "false_positive",
    "expected_seasonality",
    "duplicate_signal",
    "wrong_owner",
    "unclear_explanation",
    "useful_recommendation",
    "low_business_impact",
    "needs_more_evidence",
    "threshold_too_sensitive",
    "threshold_too_loose",
    "other",
]
FeedbackScope = Literal[
    "single_event",
    "same_rule_entity",
    "same_rule_period",
    "pattern_30d",
    "pattern_90d",
    "until_reviewed",
]
FeedbackTargetType = Literal["anomaly", "explanation", "recommendation", "report"]
FeedbackDecision = Literal[
    "log_only",
    "suppress_similar",
    "adjust_threshold",
    "reroute_owner",
    "regenerate_explanation",
    "regenerate_recommendation",
    "escalate_to_human",
    "update_customer_profile",
    "record_outcome",
]


class FeedbackRecord(TypedDict, total=False):
    feedback_id: str
    company_id: str
    event_key: str
    user_id: str
    user_role: str
    target_type: FeedbackTargetType
    target_id: str
    rating: FeedbackRating
    reason_code: FeedbackReasonCode
    free_text_comment: str
    action_taken: str
    business_outcome: str
    scope: FeedbackScope
    threshold: float
    threshold_condition: str
    owner_role: str
    metadata: Dict[str, Any]
    timestamp: str


class SuppressionRule(TypedDict, total=False):
    suppression_id: str
    company_id: str
    event_key: str
    scope: FeedbackScope
    duration_days: int | None
    reason_code: FeedbackReasonCode
    created_at: str
    metadata: Dict[str, Any]


class OutcomeRecord(TypedDict, total=False):
    outcome_id: str
    company_id: str
    event_key: str
    status: str
    estimated_value_recovered: float
    resolution_days: int | None
    note: str
    timestamp: str


class CompanyFeedbackProfile(TypedDict, total=False):
    company_id: str
    preferred_alert_thresholds: Dict[str, float]
    owner_mappings: Dict[str, str]
    severity_preferences: Dict[str, str]
    accepted_anomaly_patterns: List[str]
    suppressed_patterns: List[str]
    disliked_recommendation_styles: List[str]
    explanation_depth: str
    explanation_preferences: List[str]
    feedback_summary: Dict[str, int]
    last_updated: str


class FeedbackAnalytics(TypedDict, total=False):
    company_id: str
    total_feedback: int
    rating_breakdown: Dict[str, int]
    top_reason_codes: List[Dict[str, Any]]
    accepted_recommendation_signals: List[str]
    noisy_signal_patterns: List[str]
    low_trust_explanations: List[str]
    top_owner_corrections: List[Dict[str, Any]]
    recent_outcomes: List[OutcomeRecord]


class NewFeedbackState(TypedDict, total=False):
    company_id: str
    event_key: str
    messages: List[Dict[str, Any]]
    user_id: str
    user_role: str
    context: Dict[str, Any]
    feedback_record: FeedbackRecord
    decisions: List[FeedbackDecision]
    execution_results: List[Dict[str, Any]]
    company_profile: CompanyFeedbackProfile
    analytics: FeedbackAnalytics
    outcome_record: OutcomeRecord
    reply: str


FEEDBACK_RECORDS: List[FeedbackRecord] = []
SUPPRESSION_RULES: List[SuppressionRule] = []
OUTCOME_RECORDS: List[OutcomeRecord] = []
COMPANY_FEEDBACK_MEMORY: Dict[str, CompanyFeedbackProfile] = {}
COMPANY_FEEDBACK_ANALYTICS: Dict[str, FeedbackAnalytics] = {}


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_profile(company_id: str) -> CompanyFeedbackProfile:
    return {
        "company_id": company_id,
        "preferred_alert_thresholds": {},
        "owner_mappings": {},
        "severity_preferences": {},
        "accepted_anomaly_patterns": [],
        "suppressed_patterns": [],
        "disliked_recommendation_styles": [],
        "explanation_depth": "standard",
        "explanation_preferences": [],
        "feedback_summary": {},
        "last_updated": _utcnow(),
    }


def _get_or_create_profile(company_id: str) -> CompanyFeedbackProfile:
    profile = COMPANY_FEEDBACK_MEMORY.get(company_id)
    if not profile:
        profile = _default_profile(company_id)
        COMPANY_FEEDBACK_MEMORY[company_id] = profile
    return profile


def _latest_user_message(state: NewFeedbackState) -> str:
    for msg in reversed(state.get("messages", [])):
        if msg.get("role") == "user":
            return str(msg.get("content", ""))
    return ""


def _extract_threshold(text: str) -> float | None:
    match = re.search(r"\$?\s*([0-9][0-9,]*\.?[0-9]*)", text)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _classify_rating(text: str) -> FeedbackRating:
    lowered = text.lower()
    positive_terms = ["good", "helpful", "correct", "great", "thumbs up", "useful"]
    negative_terms = ["bad", "wrong", "unclear", "noisy", "thumbs down", "not helpful"]
    if any(term in lowered for term in positive_terms):
        return "up"
    if any(term in lowered for term in negative_terms):
        return "down"
    return "neutral"


def _classify_target_type(text: str) -> FeedbackTargetType:
    lowered = text.lower()
    if "recommend" in lowered or "owner" in lowered or "action" in lowered:
        return "recommendation"
    if "report" in lowered or "html" in lowered:
        return "report"
    if "explain" in lowered or "evidence" in lowered or "why" in lowered:
        return "explanation"
    return "anomaly"


def _classify_reason(text: str) -> FeedbackReasonCode:
    lowered = text.lower()
    reason_rules = [
        ("false_positive", ["false positive", "not real", "incorrect signal"]),
        ("expected_seasonality", ["expected", "seasonal", "quarter close", "normal this quarter"]),
        ("duplicate_signal", ["duplicate", "already saw this", "same signal"]),
        ("wrong_owner", ["wrong owner", "assign owner", "should go to", "route to"]),
        ("unclear_explanation", ["unclear", "not clear", "confusing explanation"]),
        ("useful_recommendation", ["good recommendation", "helpful recommendation", "useful"]),
        ("low_business_impact", ["low impact", "not material", "not important"]),
        ("needs_more_evidence", ["more evidence", "show details", "need proof"]),
        ("threshold_too_sensitive", ["too sensitive", "too many alerts", "only show if above"]),
        ("threshold_too_loose", ["missed this", "too loose", "should catch smaller"]),
    ]
    for code, triggers in reason_rules:
        if any(trigger in lowered for trigger in triggers):
            return code  # type: ignore[return-value]
    return "other"


def _classify_scope(text: str) -> FeedbackScope:
    lowered = text.lower()
    if "until reviewed" in lowered or "forever" in lowered:
        return "until_reviewed"
    if "90 day" in lowered or "90-day" in lowered or "quarter" in lowered:
        return "pattern_90d"
    if "30 day" in lowered or "30-day" in lowered or "month" in lowered:
        return "pattern_30d"
    if "same period" in lowered:
        return "same_rule_period"
    if "same customer" in lowered or "same vendor" in lowered or "same entity" in lowered:
        return "same_rule_entity"
    return "single_event"


def _extract_owner(text: str) -> str | None:
    match = re.search(r"(?:assign owner to|owner should be|route to|should go to)\s+([a-z0-9 &/-]+)", text.lower())
    if not match:
        return None
    owner = match.group(1).strip(" .")
    return owner.title() if owner else None


def _infer_decisions(record: FeedbackRecord) -> List[FeedbackDecision]:
    comment = record.get("free_text_comment", "").lower()
    decisions: List[FeedbackDecision] = ["log_only", "update_customer_profile"]

    if record.get("reason_code") == "expected_seasonality" or "suppress" in comment:
        decisions.append("suppress_similar")
    if record.get("reason_code") in {"threshold_too_sensitive", "threshold_too_loose"}:
        decisions.append("adjust_threshold")
    if record.get("reason_code") == "wrong_owner" or record.get("owner_role"):
        decisions.append("reroute_owner")
        decisions.append("regenerate_recommendation")
    if record.get("reason_code") in {"unclear_explanation", "needs_more_evidence"}:
        decisions.append("regenerate_explanation")
    if record.get("target_type") == "recommendation" and record.get("rating") == "down":
        decisions.append("regenerate_recommendation")
    if "resolved" in comment or "closed" in comment or "recovered" in comment:
        decisions.append("record_outcome")
    if record.get("rating") == "down" and record.get("reason_code") == "false_positive":
        decisions.append("escalate_to_human")

    ordered: List[FeedbackDecision] = []
    for decision in decisions:
        if decision not in ordered:
            ordered.append(decision)
    return ordered


def _pattern_key(record: FeedbackRecord) -> str:
    return f"{record.get('company_id', '')}:{record.get('event_key', '')}:{record.get('reason_code', 'other')}"


@tool("store_structured_feedback", return_direct=False)
def store_structured_feedback(record: FeedbackRecord) -> str:
    """Persist one structured feedback record for later analytics and personalization."""
    FEEDBACK_RECORDS.append(record)
    return f"Stored feedback {record['feedback_id']} for {record['company_id']}."


@tool("suppress_pattern", return_direct=False)
def suppress_pattern(
    company_id: str,
    event_key: str,
    scope: FeedbackScope,
    reason_code: FeedbackReasonCode,
) -> str:
    """Create a scoped suppression rule for a noisy or expected anomaly pattern."""
    duration_map = {
        "single_event": 0,
        "same_rule_entity": 30,
        "same_rule_period": 30,
        "pattern_30d": 30,
        "pattern_90d": 90,
        "until_reviewed": None,
    }
    SUPPRESSION_RULES.append(
        {
            "suppression_id": str(uuid.uuid4()),
            "company_id": company_id,
            "event_key": event_key,
            "scope": scope,
            "duration_days": duration_map[scope],
            "reason_code": reason_code,
            "created_at": _utcnow(),
            "metadata": {"pattern_key": f"{company_id}:{event_key}:{scope}"},
        }
    )
    return f"Suppression rule created for {event_key} with scope={scope}."


@tool("update_owner_mapping", return_direct=False)
def update_owner_mapping(
    company_id: str,
    event_key: str,
    owner_role: str,
) -> str:
    """Store the preferred owner routing for a given event pattern within a company."""
    profile = _get_or_create_profile(company_id)
    profile["owner_mappings"][event_key] = owner_role
    profile["last_updated"] = _utcnow()
    return f"Owner mapping for {event_key} updated to {owner_role}."


@tool("adjust_alert_threshold", return_direct=False)
def adjust_alert_threshold(
    company_id: str,
    event_key: str,
    threshold: float,
    condition: str = "above",
) -> str:
    """Update the company-specific alert threshold preference for an event pattern."""
    profile = _get_or_create_profile(company_id)
    key = f"{event_key}:{condition}"
    profile["preferred_alert_thresholds"][key] = threshold
    profile["last_updated"] = _utcnow()
    return f"Alert threshold for {event_key} set to {condition} {threshold:.2f}."


@tool("regenerate_explanation_v2", return_direct=False)
def regenerate_explanation_v2(
    company_id: str,
    event_key: str,
    reason_code: FeedbackReasonCode,
    note: str = "",
) -> str:
    """Queue a deeper explanation refresh when users ask for more evidence or clarity."""
    return (
        f"Queued explanation refresh for {event_key} in {company_id} "
        f"because {reason_code}. {note}".strip()
    )


@tool("regenerate_recommendation_v2", return_direct=False)
def regenerate_recommendation_v2(
    company_id: str,
    event_key: str,
    note: str = "",
) -> str:
    """Queue a recommendation refresh using the user's corrective feedback."""
    return f"Queued recommendation refresh for {event_key} in {company_id}. {note}".strip()


@tool("record_feedback_outcome", return_direct=False)
def record_feedback_outcome(
    company_id: str,
    event_key: str,
    status: str,
    estimated_value_recovered: float = 0.0,
    resolution_days: int | None = None,
    note: str = "",
) -> str:
    """Track downstream business outcome so feedback links to realized ROI."""
    OUTCOME_RECORDS.append(
        {
            "outcome_id": str(uuid.uuid4()),
            "company_id": company_id,
            "event_key": event_key,
            "status": status,
            "estimated_value_recovered": estimated_value_recovered,
            "resolution_days": resolution_days,
            "note": note,
            "timestamp": _utcnow(),
        }
    )
    return f"Recorded outcome for {event_key} with status={status}."


@tool("get_feedback_intelligence", return_direct=False)
def get_feedback_intelligence(company_id: str) -> Dict[str, Any]:
    """Summarize the main feedback trends for a company from stored records and outcomes."""
    records = [r for r in FEEDBACK_RECORDS if r.get("company_id") == company_id]
    outcomes = [o for o in OUTCOME_RECORDS if o.get("company_id") == company_id][-5:]

    rating_counter = Counter(r.get("rating", "neutral") for r in records)
    reason_counter = Counter(r.get("reason_code", "other") for r in records)
    owner_counter = Counter(
        (r.get("event_key", ""), r.get("owner_role", ""))
        for r in records
        if r.get("owner_role")
    )

    intelligence: FeedbackAnalytics = {
        "company_id": company_id,
        "total_feedback": len(records),
        "rating_breakdown": dict(rating_counter),
        "top_reason_codes": [
            {"reason_code": reason, "count": count}
            for reason, count in reason_counter.most_common(5)
        ],
        "accepted_recommendation_signals": [
            r.get("event_key", "")
            for r in records
            if r.get("target_type") == "recommendation" and r.get("rating") == "up"
        ][:5],
        "noisy_signal_patterns": [
            _pattern_key(r)
            for r in records
            if r.get("reason_code") in {"false_positive", "duplicate_signal", "threshold_too_sensitive"}
        ][:5],
        "low_trust_explanations": [
            r.get("event_key", "")
            for r in records
            if r.get("target_type") == "explanation"
            and r.get("reason_code") in {"unclear_explanation", "needs_more_evidence"}
        ][:5],
        "top_owner_corrections": [
            {"event_key": event_key, "owner_role": owner_role, "count": count}
            for (event_key, owner_role), count in owner_counter.most_common(5)
        ],
        "recent_outcomes": outcomes,
    }
    COMPANY_FEEDBACK_ANALYTICS[company_id] = intelligence
    return intelligence


def parse_feedback_node(state: NewFeedbackState) -> NewFeedbackState:
    company_id = state.get("company_id") or state.get("context", {}).get("company_id") or ""
    event_key = state.get("event_key") or state.get("context", {}).get("event_key") or ""
    text = _latest_user_message(state)

    record: FeedbackRecord = {
        "feedback_id": str(uuid.uuid4()),
        "company_id": company_id,
        "event_key": event_key,
        "user_id": state.get("user_id", "unknown-user"),
        "user_role": state.get("user_role", "finance-user"),
        "target_type": _classify_target_type(text),
        "target_id": event_key,
        "rating": _classify_rating(text),
        "reason_code": _classify_reason(text),
        "free_text_comment": text,
        "action_taken": "",
        "business_outcome": "",
        "scope": _classify_scope(text),
        "threshold": _extract_threshold(text) or 0.0,
        "threshold_condition": "above",
        "owner_role": _extract_owner(text) or "",
        "metadata": {
            "source": "new_feedback_agent",
            "context": state.get("context", {}),
        },
        "timestamp": _utcnow(),
    }

    state["company_id"] = company_id
    state["event_key"] = event_key
    state["feedback_record"] = record
    state["decisions"] = _infer_decisions(record)
    return state


def execute_decisions_node(state: NewFeedbackState) -> NewFeedbackState:
    record = state["feedback_record"]
    company_id = record["company_id"]
    event_key = record["event_key"]
    results: List[Dict[str, Any]] = []

    results.append(
        {
            "decision": "log_only",
            "result": store_structured_feedback.invoke({"record": record}),
        }
    )

    for decision in state.get("decisions", []):
        if decision == "suppress_similar":
            results.append(
                {
                    "decision": decision,
                    "result": suppress_pattern.invoke(
                        {
                            "company_id": company_id,
                            "event_key": event_key,
                            "scope": record["scope"],
                            "reason_code": record["reason_code"],
                        }
                    ),
                }
            )
        elif decision == "adjust_threshold" and record.get("threshold", 0.0) > 0:
            results.append(
                {
                    "decision": decision,
                    "result": adjust_alert_threshold.invoke(
                        {
                            "company_id": company_id,
                            "event_key": event_key,
                            "threshold": record["threshold"],
                            "condition": record.get("threshold_condition", "above"),
                        }
                    ),
                }
            )
        elif decision == "reroute_owner" and record.get("owner_role"):
            results.append(
                {
                    "decision": decision,
                    "result": update_owner_mapping.invoke(
                        {
                            "company_id": company_id,
                            "event_key": event_key,
                            "owner_role": record["owner_role"],
                        }
                    ),
                }
            )
        elif decision == "regenerate_explanation":
            results.append(
                {
                    "decision": decision,
                    "result": regenerate_explanation_v2.invoke(
                        {
                            "company_id": company_id,
                            "event_key": event_key,
                            "reason_code": record["reason_code"],
                            "note": record.get("free_text_comment", ""),
                        }
                    ),
                }
            )
        elif decision == "regenerate_recommendation":
            results.append(
                {
                    "decision": decision,
                    "result": regenerate_recommendation_v2.invoke(
                        {
                            "company_id": company_id,
                            "event_key": event_key,
                            "note": record.get("free_text_comment", ""),
                        }
                    ),
                }
            )
        elif decision == "record_outcome":
            recovered = record.get("threshold", 0.0) if "recover" in record.get("free_text_comment", "").lower() else 0.0
            results.append(
                {
                    "decision": decision,
                    "result": record_feedback_outcome.invoke(
                        {
                            "company_id": company_id,
                            "event_key": event_key,
                            "status": "resolved",
                            "estimated_value_recovered": recovered,
                            "resolution_days": None,
                            "note": record.get("free_text_comment", ""),
                        }
                    ),
                }
            )
        elif decision == "escalate_to_human":
            results.append(
                {
                    "decision": decision,
                    "result": (
                        f"Escalated {event_key} for analyst review due to "
                        f"{record.get('reason_code', 'other')}."
                    ),
                }
            )

    state["execution_results"] = results
    return state


def update_company_memory_node(state: NewFeedbackState) -> NewFeedbackState:
    record = state["feedback_record"]
    profile = _get_or_create_profile(record["company_id"])

    reason = record.get("reason_code", "other")
    summary = profile.get("feedback_summary", {})
    summary[reason] = summary.get(reason, 0) + 1
    profile["feedback_summary"] = summary

    if record.get("owner_role"):
        profile["owner_mappings"][record["event_key"]] = record["owner_role"]

    if record.get("scope") != "single_event":
        pattern = f"{record['event_key']}:{record['scope']}"
        if pattern not in profile["suppressed_patterns"]:
            profile["suppressed_patterns"].append(pattern)

    if reason in {"unclear_explanation", "needs_more_evidence"}:
        profile["explanation_depth"] = "deep"
        if reason not in profile["explanation_preferences"]:
            profile["explanation_preferences"].append(reason)

    if record.get("target_type") == "recommendation" and record.get("rating") == "down":
        style = "needs-owner-specific-actions"
        if style not in profile["disliked_recommendation_styles"]:
            profile["disliked_recommendation_styles"].append(style)

    if record.get("target_type") == "recommendation" and record.get("rating") == "up":
        pattern = record.get("event_key", "")
        if pattern and pattern not in profile["accepted_anomaly_patterns"]:
            profile["accepted_anomaly_patterns"].append(pattern)

    if record.get("threshold", 0.0) > 0:
        key = f"{record['event_key']}:{record.get('threshold_condition', 'above')}"
        profile["preferred_alert_thresholds"][key] = float(record["threshold"])

    profile["last_updated"] = _utcnow()
    COMPANY_FEEDBACK_MEMORY[record["company_id"]] = profile
    state["company_profile"] = profile
    return state


def analyze_feedback_node(state: NewFeedbackState) -> NewFeedbackState:
    company_id = state["feedback_record"]["company_id"]
    analytics = get_feedback_intelligence.invoke({"company_id": company_id})
    state["analytics"] = analytics
    return state


def compose_reply_node(state: NewFeedbackState) -> NewFeedbackState:
    record = state["feedback_record"]
    decisions = state.get("decisions", [])
    analytics = state.get("analytics", {})

    action_lines = []
    for item in state.get("execution_results", []):
        decision = item.get("decision", "")
        if decision == "log_only":
            continue
        action_lines.append(decision.replace("_", " "))

    if not action_lines:
        action_summary = "logged your feedback"
    else:
        action_summary = ", ".join(action_lines)

    state["reply"] = (
        f"Feedback captured for {record.get('event_key', 'the selected signal')}. "
        f"I {action_summary}. "
        f"Top issue trends for {record.get('company_id', '')}: "
        f"{analytics.get('top_reason_codes', [])[:2]}"
    )
    return state


graph = StateGraph(NewFeedbackState)
graph.add_node("parse", parse_feedback_node)
graph.add_node("execute", execute_decisions_node)
graph.add_node("memory", update_company_memory_node)
graph.add_node("analytics", analyze_feedback_node)
graph.add_node("reply", compose_reply_node)

graph.set_entry_point("parse")
graph.add_edge("parse", "execute")
graph.add_edge("execute", "memory")
graph.add_edge("memory", "analytics")
graph.add_edge("analytics", "reply")
graph.add_edge("reply", END)

NEW_FEEDBACK_GRAPH = graph.compile()
