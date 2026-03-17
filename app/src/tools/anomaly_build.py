# app/src/tools/anomaly_build.py
from typing import Dict, Any, Optional
from datetime import datetime
import hashlib

from app.src.core.config import METRIC_DOMAIN_MAP  # if you use it elsewhere


def _dimension_level_from_entity_type(entity_type: str) -> str:
    if entity_type == "overall":
        return "overall"
    if entity_type == "vendor":
        return "per_vendor"
    if entity_type == "customer":
        return "per_customer"
    if entity_type == "payment":
        return "per_payment"
    if entity_type == "transaction":
        return "per_transaction"
    return "other"


def make_anomaly_id(ev: Dict[str, Any]) -> str:
    """
    Short, opaque anomaly_id for UI, e.g. 'dd38d9004f0484df'.
    """
    base = "|".join(
        [
            str(ev.get("company_id")),
            str(ev.get("metric_id") or ev.get("metric_key")),
            str(ev.get("period")),
            str(ev.get("entity_type")),
            str(ev.get("entity_id")),
            str(ev.get("rule_id")),
        ]
    )
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]


def make_event_key(ev: Dict[str, Any]) -> str:
    """
    Stable *composite* event key used for storage & joins, e.g.
    'CLOUDCO|REVCUSTOMERDROP|2023-09|ACME'.
    """
    return "|".join(
        [
            str(ev.get("company_id")),
            str(ev.get("rule_id")),
            str(ev.get("period")),
            str(ev.get("entity_id")),
        ]
    )


# -------------------- Class A builder -------------------- #

def build_anomaly_row(
    company_id: str,
    metric_domain: str,
    metric_id: str,
    period: str,
    entity_type: str,
    entity_id: Optional[str],
    baseline_period: str,
    baseline_value: float,
    current_value: float,
    rule_id: str,
    min_abs: float,
    min_pct: float,
) -> Dict[str, Any]:
    """
    Canonical Class A anomaly event schema for Detect (economic reality).
    """
    baseline_value = float(baseline_value)
    current_value = float(current_value)

    delta_abs = current_value - baseline_value
    delta_pct = (delta_abs / baseline_value) if baseline_value != 0 else 0.0

    direction = "spike" if delta_abs > 0 else "drop"
    dimension_level = _dimension_level_from_entity_type(entity_type)

    effective_min_abs = min_abs if min_abs > 0 else 1.0
    effective_min_pct = min_pct if min_pct > 0 else 1.0

    priority = min(
        1.0,
        0.5 * (abs(delta_pct) / effective_min_pct)
        + 0.5 * (abs(delta_abs) / (effective_min_abs * 2)),
    )

    class_label = "A"
    severity_score = priority
    driver_id = entity_id

    summary = (
        f"[{metric_domain}] {metric_id} {direction} for {entity_type}={entity_id} "
        f"in {period} vs {baseline_period} (Δ={delta_abs:.2f}, {delta_pct*100:.1f}%)"
    )

    ev: Dict[str, Any] = {
        "class": class_label,
        "domain": metric_domain,
        "driver_id": driver_id,
        "metric_id": metric_id,
        "metric_key": metric_id,
        "company_id": company_id,
        "period": period,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "dimension_level": dimension_level,
        "direction": direction,
        "baseline_period": baseline_period,
        "baseline_value": baseline_value,
        "current_value": current_value,
        "variance_abs": delta_abs,
        "variance_pct": delta_pct,
        "priority_score": priority,
        "severity_score": severity_score,
        "rule_id": rule_id,
        "transaction_ids": None,
        "status": "open",
        "summary": summary,
        "created_at": datetime.utcnow().isoformat(),
    }

    # storage join key (composite) + UI id (hex)
    ev["event_key"] = make_event_key(ev)
    ev["anomaly_id"] = make_anomaly_id(ev)

    return ev


# -------------------- Class B builder -------------------- #

def build_anomaly_row_b(
    company_id: str,
    metric_domain: str,
    metric_id: str,
    period: str,
    entity_type: str,
    entity_id: Optional[str],
    rule_id: str,
    *,
    severity: str = "medium",
    details: Optional[str] = None,
    baseline_value: Optional[float] = None,
    current_value: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Canonical Class B anomaly event schema (process/control anomalies).
    """
    dimension_level = _dimension_level_from_entity_type(entity_type)

    severity_map = {"low": 0.3, "medium": 0.6, "high": 0.9}
    severity_score = severity_map.get(severity, 0.6)

    if baseline_value is not None and current_value is not None:
        delta_abs = float(current_value) - float(baseline_value)
        delta_pct = (
            (delta_abs / float(baseline_value)) if baseline_value not in (0, None) else 0.0
        )
    else:
        delta_abs = None
        delta_pct = None

    if delta_abs is None:
        direction: Optional[str] = None
    else:
        direction = "spike" if delta_abs > 0 else "drop" if delta_abs < 0 else "flat"

    summary = details or (
        f"[{metric_domain}] Class B {rule_id} for {entity_type}={entity_id} in {period}"
    )

    ev: Dict[str, Any] = {
        "class": "B",
        "domain": metric_domain,
        "driver_id": entity_id,
        "metric_id": metric_id,
        "metric_key": metric_id,
        "company_id": company_id,
        "period": period,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "dimension_level": dimension_level,
        "direction": direction,
        "baseline_period": None,
        "baseline_value": baseline_value,
        "current_value": current_value,
        "variance_abs": delta_abs,
        "variance_pct": delta_pct,
        "priority_score": severity_score,
        "severity_score": severity_score,
        "rule_id": rule_id,
        "transaction_ids": None,
        "status": "open",
        "summary": summary,
        "created_at": datetime.utcnow().isoformat(),
    }

    ev["event_key"] = make_event_key(ev)
    ev["anomaly_id"] = make_anomaly_id(ev)

    return ev
