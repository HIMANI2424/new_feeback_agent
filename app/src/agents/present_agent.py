# app/src/agents/present_agent.py

from typing import Dict, Any, List
from langgraph.graph import StateGraph, END
from jinja2 import Template

from app.src.core.state import PresentState


def build_present_report(state: PresentState) -> Dict[str, Any]:
    company_id = state["company_id"]
    event_key = state["selected_event_key"]

    # 1) Detect: find anomaly row
    events: List[Dict[str, Any]] = state.get("anomaly_events", [])
    anomaly = next(
        (e for e in events if e.get("event_key") == event_key),
        {},
    )

    metric_id = anomaly.get("metric_id", "N/A")
    period = anomaly.get("period", "N/A")
    entity_type = anomaly.get("entity_type", "N/A")
    entity_id = anomaly.get("entity_id", "N/A")
    val_raw = anomaly.get("variance_abs")
    if val_raw is None:
        val_raw = anomaly.get("delta_abs", 0.0)
    variance_abs = float(val_raw) if val_raw is not None else 0.0
    
    variance_pct = anomaly.get("variance_pct", 0.0)
    severity = anomaly.get("severity", "medium")
    rule_id = anomaly.get("rule_id", "N/A")

    # 2) Explain: RCA summary + rows (LLM + Raw)
    rca_results: List[Dict[str, Any]] = state.get("rca_results", [])
    rca = next((r for r in rca_results if r.get("event_key") == event_key), {})
    rca_summary = rca.get("summary", "No RCA summary available.")
    rca_rows = rca.get("rows", [])[:10]  # top LLM drivers
    rca_builder_rows = rca.get("builder_rows", [])[:10] # top deterministic drivers

    # 3) Evidence Loaders
    evidence_links = rca.get("evidence_links", [])
    raw_evidence_list = rca.get("evidence", [])
    raw_evidence_txns = []
    raw_evidence_keys = []
    if raw_evidence_list:
        txns = raw_evidence_list[0].get("txns", [])
        if txns and isinstance(txns, list):
            raw_evidence_txns = txns[:5] # front 5 txns
            raw_evidence_keys = list(txns[0].keys())[:5]

    # 4) Recommend: measures & actions
    recommendations: List[Dict[str, Any]] = state.get("recommendations", [])
    
    # 5) Detect Insights Summarized
    overall_insights = state.get("detect_insights", "No overall insights available.")

    is_normal = (
        not event_key or 
        severity.upper() == "NORMAL" or 
        event_key in ["NORMAL", "NORMAL_WEEK"]
    )

    if is_normal:
        tmpl = Template(
            """
            <h2>Zavvis Weekly Control Report — {{ company_id }}</h2>
            <p>
              <b>Period:</b> {{ period }}<br/>
              <b>Scope:</b> Core Financial Behaviors<br/>
              <b>Overall State:</b> NORMAL
            </p>
    
            <h4>1. Control Overview (Detect)</h4>
            <p>
              All monitored financial behaviors remain within established baseline ranges for the current period.<br/>
              No material deviations detected.<br/>
              Variance across core metrics remains within expected thresholds.<br/>
              <b>State: NORMAL</b><br/>
              Monitoring continues across revenue, customer concentration, vendor concentration, AR aging, and cash metrics.
            </p>
    
            <h4>2. Behavioral Assessment (Explain)</h4>
            <ul>
              <li><b>Revenue Cadence:</b> Stable</li>
              <li><b>Customer Concentration:</b> Unchanged</li>
              <li><b>Vendor Concentration:</b> Stable</li>
              <li><b>AR Aging Profile:</b> Consistent with baseline</li>
              <li><b>Cash Conversion Cycle:</b> Within normal range</li>
            </ul>
            <p>
              No structural behavior shifts detected.<br/>
              No persistence flags triggered.<br/>
              The financial system is operating within expected behavioral parameters.
            </p>
    
            <h4>3. Stability Context</h4>
            <p>
              No abnormal transaction patterns identified.<br/>
              No invoice irregularities detected.<br/>
              No process integrity breaks observed.<br/>
              Behavioral persistence remains consistent with historical baselines.<br/><br/>
              <b>Escalation Risk:</b> None<br/>
              <b>Monitoring Status:</b> Active
            </p>
    
            <h4>4. Financial Impact Context</h4>
            <p>
              <b>Impact Category:</b> Control Assurance<br/>
              <b>Priority Level:</b> Routine Monitoring<br/><br/>
              No revenue at risk identified this period.<br/>
              No material cost deviations observed.
            </p>
    
            <h4>5. Recommended Actions</h4>
            <p>
              No immediate action required.<br/>
              Continue standard operational cadence.<br/>
              Next automated evaluation scheduled as planned.
            </p>
    
            <h4>Executive Summary</h4>
            <p>
              All monitored financial behaviors remain within expected ranges.<br/>
              No early-warning signals detected.<br/><br/>
              <b>Zavvis monitoring remains active.</b>
            </p>
            """
        )
    else:
        tmpl = Template(
            """
            <h2>Signal Report – {{ company_id }}</h2>
            <h3>Event: {{ event_key }}</h3>
    
            <h4>1. Signal overview (Detect)</h4>
            <p>
              <b>Metric:</b> {{ metric_id }}<br/>
              <b>Period:</b> {{ period }}<br/>
              <b>Entity:</b> {{ entity_type }} = {{ entity_id }}<br/>
              <b>Variance:</b> {{ "%.2f" % variance_abs }} ({{ "%.2f" % variance_pct }}%)<br/>
              <b>Rule / Class:</b> {{ rule_id }}<br/>
              <b>Severity:</b> {{ severity }}
            </p>
    
            <h4>2. Causal Driver Synthesis (Explain)</h4>
            <p>{{ rca_summary }}</p>
    
            {% if rca_rows %}
            <h5>A. High-Level AI Causal Driver Synthesis</h5>
            <table border="1" cellpadding="4" cellspacing="0">
              <tr>
                <th>Factor</th>
                <th>Evidence</th>
                <th>Impact Direction</th>
                <th>Confidence</th>
                <th>Recommended Action</th>
              </tr>
              {% for r in rca_rows %}
              <tr>
                <td>{{ r.get("factor", r.get("driver_key", "Unknown Factor")) }}</td>
                <td>{{ r.get("evidence", r.get("driver_dimension", "No evidence provided.")) }}</td>
                <td>{{ r.get("impact_direction", "N/A") }}</td>
                <td>{{ r.get("confidence", "N/A") }}</td>
                <td>{{ r.get("recommended_action", "N/A") }}</td>
              </tr>
              {% endfor %}
            </table>
            {% endif %}
    
            {% if rca_builder_rows %}
            <h5>B. Raw Deterministic Causal Builders</h5>
            <table border="1" cellpadding="4" cellspacing="0">
              <tr>
                <th>Driver Key</th>
                <th>Dimension</th>
                <th>Value</th>
                <th>Impact</th>
                <th>Variance</th>
              </tr>
              {% for r in rca_builder_rows %}
              <tr>
                <td>{{ r.get("driver_key", "N/A") }}</td>
                <td>{{ r.get("driver_dimension", "N/A") }}</td>
                <td>{{ r.get("driver_value", "N/A") }}</td>
                <td>{{ r.get("impact_direction", "N/A") }}</td>
                <td>{{ r.get("variance_contribution", "N/A") }}</td>
              </tr>
              {% endfor %}
            </table>
            {% endif %}
    
            {% if raw_evidence_txns and raw_evidence_keys %}
            <h5>C. Raw Evidence Loader (Sample Transactions)</h5>
            <table border="1" cellpadding="4" cellspacing="0">
              <tr>
                {% for k in raw_evidence_keys %}
                  <th>{{ k }}</th>
                {% endfor %}
              </tr>
              {% for txn in raw_evidence_txns %}
              <tr>
                {% for k in raw_evidence_keys %}
                  <td>{{ txn[k] }}</td>
                {% endfor %}
              </tr>
              {% endfor %}
            </table>
            {% endif %}
    
            {% if recommendations %}
            <h4>3. Recommended measures & business actions (Recommend)</h4>
            {% for rec in recommendations %}
              <div style="background:#f9f9f9; padding:10px; margin-bottom:10px; border-left:4px solid #0056b3;">
                <p><strong>Executive Summary:</strong> {{ rec.get("summary") }}</p>
                <p>
                  <b>Impact Category:</b> {{ rec.get("impact_category") }} | 
                  <b>Priority:</b> {{ rec.get("priority_level") }} | 
                  <b>Value at Risk:</b> ${{ "%.2f" % rec.get("economic_context", {}).get("estimated_value_at_risk", 0.0) }}
                </p>
                <h5>Corrective Actions</h5>
                <ul>
                  {% for act in rec.get("actions", []) %}
                  <li>
                    <b>{{ act.get("action") }}</b><br/>
                    <i>Owner: {{ act.get("owner_role") }} | Timeline: {{ act.get("suggested_timeline_days") }} Days | Priority: {{ act.get("priority") }}</i>
                  </li>
                  {% endfor %}
                </ul>
              </div>
            {% endfor %}
            {% endif %}
    
            {% if evidence_links %}
            <h4>4. Supporting Evidence Links</h4>
            <ul>
              {% for link in evidence_links %}
                <li><a href="{{ link.url }}">{{ link.name }}</a></li>
              {% endfor %}
            </ul>
            {% endif %}
    
            <h4>5. Overall Detect Insights</h4>
            <p>{{ overall_insights }}</p>
    
            <h4>6. Executive summary</h4>
            <p>
              This report summarizes a {{ severity }} {{ rule_id }} signal for {{ company_id }},
              quantifies its impact, explains the main drivers, and lists concrete
              measures and actions to prevent similar events in the future.
            </p>
            """
        )

    html = tmpl.render(
        company_id=company_id,
        event_key=event_key,
        metric_id=metric_id,
        period=period,
        entity_type=entity_type,
        entity_id=entity_id,
        variance_abs=variance_abs,
        variance_pct=variance_pct,
        rule_id=rule_id,
        severity=severity,
        rca_summary=rca_summary,
        rca_rows=rca_rows,
        rca_builder_rows=rca_builder_rows,
        raw_evidence_keys=raw_evidence_keys,
        raw_evidence_txns=raw_evidence_txns,
        evidence_links=evidence_links,
        recommendations=recommendations,
        overall_insights=overall_insights,
    )

    return {"html_report": html}


graph = StateGraph(PresentState)
graph.add_node("present", build_present_report)
graph.set_entry_point("present")
graph.add_edge("present", END)

PRESENT_GRAPH = graph.compile()
