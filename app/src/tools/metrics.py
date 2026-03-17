import pandas as pd
from typing import List
from datetime import datetime

from app.src.tools.data_loader import _csv, load_metric_mart
import os


def build_metric_mart() -> pd.DataFrame:
    """
    Build a Metric Mart for one demo company (CLOUDCO) with
    synthetic time series that exercise all Class A anomalies
    at least once per domain (Revenue, Vendor Cost, AR/DSO, Payments & Cash).
    """
    rows = []

    company_id = "CLOUDCO"
    years = [2023, 2024]
    periods: List[str] = [f"{y}-{m:02d}" for y in years for m in range(1, 13)]

    # ---------- 1. Revenue-level metrics ----------

    for period in periods:
        year, month = map(int, period.split("-"))
        period_date = datetime(year, month, 1)
        idx = (year - years[0]) * 12 + (month - 1)

        # base smooth trend for revenue
        base_rev = 100_000 + idx * 3_000

        # REV_VOLATILITY_REGIME_SHIFT: 2024-07..2024-12 very noisy vs prior
        if year == 2024 and month >= 7:
            # alternate up/down shocks
            shock = ((month % 2) * 1 - 0.5) * 30_000
        else:
            shock = 0.0

        revenue_monthly = base_rev + shock

        # CASH_SHOCK: sharp cash drop 2024-04
        base_cash = 40_000 + idx * 500.0
        if period == "2024-04":
            base_cash -= 60_000  # CASH_SHOCK

        # CASH_VOLATILITY_SHIFT: 2024-07..2024-12 noisy cash
        if year == 2024 and month >= 7:
            cash_noise = ((month % 2) * 1 - 0.5) * 15_000
        else:
            cash_noise = 0.0
        cash_balance = base_cash + cash_noise

        # AR / AP simple trends
        ar_balance = 60_000 + idx * 2_000.0
        ap_balance = 45_000 + idx * 1_500.0

        rows.extend(
            [
                dict(
                    company_id=company_id,
                    metric_key="revenue_monthly",
                    period=period,
                    period_date=period_date,
                    entity_type="overall",
                    entity_id=None,
                    value=float(revenue_monthly),
                ),
                dict(
                    company_id=company_id,
                    metric_key="ar_balance",
                    period=period,
                    period_date=period_date,
                    entity_type="overall",
                    entity_id=None,
                    value=float(ar_balance),
                ),
                dict(
                    company_id=company_id,
                    metric_key="ap_balance",
                    period=period,
                    period_date=period_date,
                    entity_type="overall",
                    entity_id=None,
                    value=float(ap_balance),
                ),
                dict(
                    company_id=company_id,
                    metric_key="cash_balance",
                    period=period,
                    period_date=period_date,
                    entity_type="overall",
                    entity_id=None,
                    value=float(cash_balance),
                ),
            ]
        )

    # ---------- 2. Revenue by customer (ACME, GLOBEX, CHURNCO) ----------

    for period in periods:
        year, month = map(int, period.split("-"))
        period_date = datetime(year, month, 1)
        idx = (year - years[0]) * 12 + (month - 1)

        base_rev = 100_000 + idx * 3_000

        acme_rev = base_rev * 0.5
        globex_rev = base_rev * 0.3
        churnco_rev = base_rev * 0.2

        # REV_CUSTOMER_DROP: ACME big drop in 2023-09
        if period == "2023-09":
            acme_rev = base_rev * 0.1

        # REV_CUSTOMER_SURGE: GLOBEX big surge in 2024-03
        if period == "2024-03":
            globex_rev = base_rev * 0.8

        # REV_VOLATILITY_REGIME_SHIFT at customer level: ACME noisy 2024-07..12
        if year == 2024 and month >= 7:
            if month % 2 == 0:
                acme_rev = base_rev * 0.8
            else:
                acme_rev = base_rev * 0.2

        # CUSTOMER_CHURN_BEHAVIOR: CHURNCO goes near-zero after 2024-05
        if year == 2024 and month >= 6:
            churnco_rev = base_rev * 0.01

        for customer, val in [
            ("ACME", acme_rev),
            ("GLOBEX", globex_rev),
            ("CHURNCO", churnco_rev),
        ]:
            rows.append(
                dict(
                    company_id=company_id,
                    metric_key="revenue_by_customer",
                    period=period,
                    period_date=period_date,
                    entity_type="customer",
                    entity_id=customer,
                    value=float(val),
                )
            )

    # ---------- 3. Vendor cost by vendor (VEND1, VEND2, NEWV) ----------

    for period in periods:
        year, month = map(int, period.split("-"))
        period_date = datetime(year, month, 1)
        idx = (year - years[0]) * 12 + (month - 1)

        base_total_vendor = 50_000 + idx * 1_500.0

        vend1 = base_total_vendor * 0.5
        vend2 = base_total_vendor * 0.5
        newv = 0.0

        # VENDOR_COST_SPIKE: VEND1 spike in 2023-11
        if period == "2023-11":
            vend1 = base_total_vendor * 1.4

        # VENDOR_COST_VOLATILITY_SHIFT: VEND2 noisy 2024-07..12
        if year == 2024 and month >= 7:
            if month % 2 == 0:
                vend2 = base_total_vendor * 0.9
            else:
                vend2 = base_total_vendor * 0.1

        # NEW_VENDOR_MATERIAL_SPEND: NEWV appears in 2024-02 with large spend
        if period == "2024-02":
            newv = base_total_vendor * 0.7

        for vendor, val in [
            ("VEND1", vend1),
            ("VEND2", vend2),
        ]:
            rows.append(
                dict(
                    company_id=company_id,
                    metric_key="vendor_cost_by_vendor",
                    period=period,
                    period_date=period_date,
                    entity_type="vendor",
                    entity_id=vendor,
                    value=float(val),
                )
            )

        if newv > 0:
            rows.append(
                dict(
                    company_id=company_id,
                    metric_key="vendor_cost_by_vendor",
                    period=period,
                    period_date=period_date,
                    entity_type="vendor",
                    entity_id="NEWV",
                    value=float(newv),
                )
            )

    # ---------- 4. AR / DSO per customer ----------

    for period in periods:
        year, month = map(int, period.split("-"))
        period_date = datetime(year, month, 1)
        idx = (year - years[0]) * 12 + (month - 1)

        # AR_CUSTOMER_SPIKE: ACME open AR spike in 2023-10
        acme_ar = 20_000 + idx * 800.0
        if period == "2023-10":
            acme_ar += 40_000

        # CHURNCO paying on time → low AR
        churnco_ar = 10_000 + idx * 300.0

        # DSO_CREEP + CHRONIC_DELINQUENCY on GLOBEX
        globex_ar = 15_000 + idx * 700.0
        globex_dso = 30 + idx * 0.5  # slowly rising

        for cust, ar_val in [
            ("ACME", acme_ar),
            ("GLOBEX", globex_ar),
            ("CHURNCO", churnco_ar),
        ]:
            rows.append(
                dict(
                    company_id=company_id,
                    metric_key="ar_balance_by_customer",
                    period=period,
                    period_date=period_date,
                    entity_type="customer",
                    entity_id=cust,
                    value=float(ar_val),
                )
            )

        rows.append(
            dict(
                company_id=company_id,
                metric_key="dso_by_customer",
                period=period,
                period_date=period_date,
                entity_type="customer",
                entity_id="GLOBEX",
                value=float(globex_dso),
            )
        )

        # AR_AGING_STRUCTURAL_SHIFT: overall % 60+ jumps from 2024-01 onward
        base_60plus = 0.10 + idx * 0.001
        if period >= "2024-01":
            base_60plus += 0.15  # structural jump

        rows.append(
            dict(
                company_id=company_id,
                metric_key="ar_aging_60_plus_share",
                period=period,
                period_date=period_date,
                entity_type="overall",
                entity_id=None,
                value=float(base_60plus),
            )
        )

    # ---------- 5. Payments / duplicate payments ----------

    for period in periods:
        year, month = map(int, period.split("-"))
        period_date = datetime(year, month, 1)

        similarity = 0.05  # low baseline
        # DUPLICATE_PAYMENT: spike in similarity 2023-12
        if period == "2023-12":
            similarity = 0.9

        rows.append(
            dict(
                company_id=company_id,
                metric_key="payment_similarity_index",
                period=period,
                period_date=period_date,
                entity_type="overall",
                entity_id=None,
                value=float(similarity),
            )
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["company_id", "metric_key", "period_date"]).reset_index(
        drop=True
    )
    return df


# -------------------------------------------------------------------
# Load metric mart from CSV in notebooks using shared path helper
# -------------------------------------------------------------------

METRIC_MART = pd.read_csv(
    _csv("metric_mart_demo.csv"),
    header=0,  # use first row as header
    names=[
        "company_id",
        "metric_key",
        "period",
        "period_date",
        "entity_type",
        "entity_id",
        "value",
    ],
)

# Ensure types are consistent
METRIC_MART["company_id"] = METRIC_MART["company_id"].astype(str)
METRIC_MART["metric_key"] = METRIC_MART["metric_key"].astype(str)
METRIC_MART["period"] = METRIC_MART["period"].astype(str)
METRIC_MART["period_date"] = METRIC_MART["period_date"].astype(str)
METRIC_MART["entity_type"] = METRIC_MART["entity_type"].astype(str)
METRIC_MART["entity_id"] = METRIC_MART["entity_id"].astype(str)

print(METRIC_MART.head())

rows_to_append = [
    {
        "company_id": "CLOUDCO",
        "metric_key": "vendor_cost_by_vendor",
        "period": "2024-12",
        "period_date": "2024-12-31",
        "entity_type": "vendor",
        "entity_id": "NEWSUP",
        "value": 8500.0,
    },
    {
        "company_id": "CLOUDCO",
        "metric_key": "vendor_cost_by_vendor",
        "period": "2024-12",
        "period_date": "2024-12-31",
        "entity_type": "vendor",
        "entity_id": "OLDHELP",
        "value": 6200.0,
    },
]

METRIC_MART = pd.concat(
    [METRIC_MART, pd.DataFrame(rows_to_append)],
    ignore_index=True,
)

# Phase 2: Unify local CSV and Azure API Databricks Gold Layer
try:
    cloud_mart = load_metric_mart(company_id="CLOUDCO")
    if not cloud_mart.empty:
        METRIC_MART = pd.concat([METRIC_MART, cloud_mart], ignore_index=True)
except Exception as e:
    print(f"Warning: Failed to fetch API Metric Mart: {e}")

try:
    local_mart = pd.read_csv(_csv("metric_mart_data.csv"))
    if not local_mart.empty:
        METRIC_MART = pd.concat([METRIC_MART, local_mart], ignore_index=True)
except Exception as e:
    print(f"Warning: Failed to load local metric_mart_data.csv: {e}")


print(
    METRIC_MART[
        (METRIC_MART["company_id"] == "CLOUDCO")
        & (METRIC_MART["metric_key"] == "vendor_cost_by_vendor")
    ]
)
