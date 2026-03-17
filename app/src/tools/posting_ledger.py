# app/src/core/posting_ledger.py

from __future__ import annotations

from typing import Optional
import pandas as pd


def build_posting_ledger_for_company(
    company_id: str,
    journal_entries: Optional[pd.DataFrame] = None,
    bills: Optional[pd.DataFrame] = None,
    invoices: Optional[pd.DataFrame] = None,
    inject_synthetic_abnormal: bool = False,
) -> pd.DataFrame:
    """
    Normalized posting ledger for B3/B4/B5 rules. [file:2]

    Input expectations (adapt to your real schemas):

        journal_entries:
            company_id, journal_entry_id, txn_date, posting_date, created_at, user_id

        bills:
            company_id, bill_id, txn_date, posting_date, created_at, user_id

        invoices:
            company_id, invoice_id, txn_date, posting_date, created_at, user_id
    """
    frames: list[pd.DataFrame] = []

    if journal_entries is not None and not journal_entries.empty:
        je = journal_entries.loc[journal_entries["company_id"] == company_id].copy()
        if not je.empty:
            je["txn_type"] = "journal_entry"
            je.rename(columns={"journal_entry_id": "transaction_id"}, inplace=True)
            frames.append(
                je[
                    [
                        c
                        for c in [
                            "company_id",
                            "transaction_id",
                            "txn_type",
                            "txn_date",
                            "posting_date",
                            "created_at",
                            "user_id",
                        ]
                        if c in je.columns
                    ]
                ]
            )

    if bills is not None and not bills.empty:
        bl = bills.loc[bills["company_id"] == company_id].copy()
        if not bl.empty:
            bl["txn_type"] = "bill"
            bl.rename(columns={"bill_id": "transaction_id"}, inplace=True)
            frames.append(
                bl[
                    [
                        c
                        for c in [
                            "company_id",
                            "transaction_id",
                            "txn_type",
                            "txn_date",
                            "posting_date",
                            "created_at",
                            "user_id",
                        ]
                        if c in bl.columns
                    ]
                ]
            )

    if invoices is not None and not invoices.empty:
        inv = invoices.loc[invoices["company_id"] == company_id].copy()
        if not inv.empty:
            inv["txn_type"] = "invoice"
            inv.rename(columns={"invoice_id": "transaction_id"}, inplace=True)
            frames.append(
                inv[
                    [
                        c
                        for c in [
                            "company_id",
                            "transaction_id",
                            "txn_type",
                            "txn_date",
                            "posting_date",
                            "created_at",
                            "user_id",
                        ]
                        if c in inv.columns
                    ]
                ]
            )

    if not frames:
        return pd.DataFrame(
            columns=[
                "company_id",
                "transaction_id",
                "txn_type",
                "txn_date",
                "posting_date",
                "created_at",
                "user_id",
            ]
        )

    posting_ledger = pd.concat(frames, ignore_index=True)

    # Ensure datetime types for date calculations (B3/B4/B5).
    for col in ["txn_date", "posting_date", "created_at"]:
        if col in posting_ledger.columns:
            posting_ledger[col] = pd.to_datetime(posting_ledger[col], errors="coerce")

    # Optional: inject synthetic abnormal postings for B5 testing only.
    if inject_synthetic_abnormal and not posting_ledger.empty:
        extra_rows = []
        base_row = posting_ledger.iloc[0].copy()

        for i in range(8):
            row = base_row.copy()
            row["transaction_id"] = f"SYN-AB-{i}"
            row["user_id"] = "synthetic-user"
            row["created_at"] = pd.Timestamp("2024-03-10 02:15:00")  # rare hour (02:00)
            row["txn_date"] = row["created_at"].date()
            row["posting_date"] = row["created_at"].date()
            extra_rows.append(row)

        posting_ledger = pd.concat(
            [posting_ledger, pd.DataFrame(extra_rows)],
            ignore_index=True,
        )

    return posting_ledger
