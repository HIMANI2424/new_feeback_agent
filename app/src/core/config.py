from typing import Dict, Literal, TypedDict


METRICS = [
    "revenue_monthly",
    "ar_balance",
    "ap_balance",
    "cash_balance",
]


METRIC_DOMAIN_MAP = {
    "revenue_monthly": "revenue",
    "revenue_by_customer": "revenue",
    "ar_balance": "ar_dso",
    "ap_balance": "vendor_cost",
    "cash_balance": "cash",
}


METRIC_THRESHOLDS = {
    "revenue_monthly": {"min_abs": 1000.0, "min_pct": 0.05},
    "revenue_by_customer": {"min_abs": 1000.0, "min_pct": 0.05},
    "ar_balance": {"min_abs": 1000.0, "min_pct": 0.05},
    "ap_balance": {"min_abs": 1000.0, "min_pct": 0.05},
    "cash_balance": {"min_abs": 1000.0, "min_pct": 0.05},
}


Domain = Literal[
    "revenue",
    "vendor_costs",
    "ar_dso",
    "payments",
    "cash",
    "gl_control",
]


class AnomalySpec(TypedDict, total=False):
    domain: Domain
    description: str
    code: str
    name: str
    severity_default: str


ANOMALIES_BY_ID: Dict[str, AnomalySpec] = {
    # Revenue
    "REVCUSTOMERDROP": {
        "domain": "revenue",
        "description": "Customer-level revenue drop driven by specific customers.",
    },
    "REVCUSTOMERSURGE": {
        "domain": "revenue",
        "description": "Customer-level revenue surge for a specific customer.",
    },
    "REVCONCENTRATIONSHIFT": {
        "domain": "revenue",
        "description": "Revenue concentration shift toward top customers.",
    },
    "REVVOLATILITYREGIMESHIFT": {
        "domain": "revenue",
        "description": "Recent revenue volatility regime change vs baseline.",
    },
    "CUSTOMERCHURNBEHAVIOR": {
        "domain": "revenue",
        "description": "Customer revenue drops to near-zero indicating churn.",
    },

    # Vendor Costs
    "VENDOR_COST_SPIKE": {
        "domain": "vendor_costs",
        "description": "One vendor spend spike in a period.",
    },
    "VENDOR_COST_VOLATILITY_SHIFT": {
        "domain": "vendor_costs",
        "description": "Vendor costs much more volatile vs baseline.",
    },
    "VENDOR_UNIT_COST_INFLATION": {
        "domain": "vendor_costs",
        "description": "Vendor unit price rising while quantities stay flat.",
    },
    "NEWVENDORMATERIALSPEND": {
        "domain": "vendor_costs",
        "description": "New vendor appears with large material spend.",
    },
    "VENDOR_CONCENTRATIONSHIFT": {
        "domain": "vendor_costs",
        "description": "Spend becomes concentrated in top-N vendors.",
    },

    # AR / DSO
    "ARCUSTOMERSPIKE": {
        "domain": "ar_dso",
        "description": "Customer-driven AR balance spike.",
    },
    "DSOCREEPCUSTOMER": {
        "domain": "ar_dso",
        "description": "Behavioral DSO creep by customer.",
    },
    "ARAGINGSTRUCTURALSHIFT": {
        "domain": "ar_dso",
        "description": "Structural shift in AR aging buckets.",
    },
    "MISSED_OR_LATE_INVOICE": {
        "code": "B10",
        "name": "Missed or late invoice cadence",
        "domain": "gl_control",
        "description": "Expected invoice cadence broken (missing or late invoices) at customer level.",
        "severity_default": "medium",
    },
    # NEW: chronic delinquency anomaly
    "CHRONICDELINQUENCY": {
        "domain": "ar_dso",
        "description": "Customer shows persistently high DSO / chronic delinquency.",
    },

    # Payments – map to B1/B2
    "DUPLICATEPAYMENTEXACT": {
        "domain": "payments",
        "description": "Duplicate vendor payments (exact).",
    },
    "NEARDUPLICATEPAYMENT": {
        "domain": "payments",
        "description": "Near-duplicate vendor payments leakage.",
    },

    # Cash
    "CASHSHOCKDRIVER": {
        "domain": "cash",
        "description": "Cash balance shock driven by few transactions.",
    },
    "CASHVOLATILITYREGIMESHIFT": {
        "domain": "cash",
        "description": "Cash flow volatility regime change.",
    },

    # GL controls – B3–B12
    "BACKDATEDPOSTING": {
        "domain": "gl_control",
        "description": "Journal posted long after its transaction date (backdating).",
    },
    "LATEPOSTING": {
        "domain": "gl_control",
        "description": "Journal posted after the defined close window.",
    },
    "ABNORMALPOSTINGTIME": {
        "domain": "gl_control",
        "description": "Posting time outside normal hours/days.",
    },
    "JOURNAL_ENTRY_SPIKE": {
        "domain": "gl_control",
        "description": "Unusual spike in manual journal entries.",
    },

    "EXCESSIVERECLASS": {
        "code": "B7",
        "name": "Excessive account reclassifications",
        "domain": "gl_control",
        "description": "Too many account reclassifications for a given account.",
        "severity_default": "medium",
    },
    "UNUSUALADJUSTMENTFREQ": {
        "code": "B8",
        "name": "Unusual adjustment entry frequency",
        "domain": "gl_control",
        "description": "Adjustment entries happening more often than historical baseline.",
        "severity_default": "medium",
    },
    "NEWCOUNTERPARTYMATERIALACTIVITY": {
        "code": "B9",
        "name": "New counterparty with material activity",
        "domain": "gl_control",
        "description": "New vendor/customer that immediately has material volume.",
        "severity_default": "high",
    },
    "EXPENSE_WRONG_ACCOUNT": {
        "code": "B11",
        "name": "Expenses posted to wrong account",
        "domain": "gl_control",
        "description": "Expenses posted to unusual accounts for that vendor.",
        "severity_default": "high",
    },
    "INCORRECT_ACCOUNT_MAPPING": {
        "code": "B12",
        "name": "Incorrect account mapping",
        "domain": "gl_control",
        "description": "Systemic mapping inconsistencies for the same transactions/accounts across runs.",
        "severity_default": "high",
    },
}
