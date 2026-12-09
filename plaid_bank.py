"""Optional bank connection through Plaid Sandbox (test banks only, no real accounts).

Enabled only when PLAID_CLIENT_ID and PLAID_SECRET are set. Transactions are converted
to the same date, description, category, amount format the CSV upload uses, so the
forecast in finance.py does not change.

Plaid's sandbox banks only return about 30 days of transactions. The forecast needs
months of history, so that month is extended back to HISTORY_MONTHS months: each
category's monthly spending is drawn from a normal distribution centered on the
observed month (standard deviation SPEND_SD of the mean), and paychecks repeat on
their detected schedule.
"""

import io
import os
import time

import numpy as np
import pandas as pd
import requests

PLAID_BASE_URL = "https://sandbox.plaid.com"
INSTITUTION_ID = os.getenv("PLAID_INSTITUTION_ID", "ins_109508")  # First Platypus Bank (sandbox)
SANDBOX_USER = os.getenv("PLAID_SANDBOX_USER", "user_transactions_dynamic")
HISTORY_MONTHS = 12
SPEND_SD = 0.15
SKIP_INFLOWS = {"TRANSFER_IN", "LOAN_DISBURSEMENTS"}  # money in that is not income


def available() -> bool:
    return bool(os.getenv("PLAID_CLIENT_ID") and os.getenv("PLAID_SECRET"))


def _post(path: str, body: dict) -> dict:
    body = {"client_id": os.environ["PLAID_CLIENT_ID"], "secret": os.environ["PLAID_SECRET"], **body}
    resp = requests.post(PLAID_BASE_URL + path, json=body, timeout=30)
    data = resp.json()
    if resp.status_code != 200:
        raise RuntimeError(f"Plaid {path}: {data.get('error_code')}: {data.get('error_message')}")
    return data


def _connect_sandbox_item() -> str:
    """Create a sandbox Item without the Link widget and return its access token."""
    public = _post("/sandbox/public_token/create", {
        "institution_id": INSTITUTION_ID,
        "initial_products": ["transactions"],
        "options": {"override_username": SANDBOX_USER, "override_password": "pass_good"},
    })["public_token"]
    return _post("/item/public_token/exchange", {"public_token": public})["access_token"]


def _checking_account_ids(access_token: str) -> set:
    accounts = _post("/accounts/get", {"access_token": access_token})["accounts"]
    return {a["account_id"] for a in accounts if a.get("subtype") == "checking"}


def _sync_transactions(access_token: str, wait_seconds: int = 90) -> list:
    """Pull all transactions with /transactions/sync, waiting for the full history.

    Plaid sends the last 30 days first, then the older history in a second update.
    """
    deadline = time.time() + wait_seconds
    while True:
        added, cursor, has_more, status = [], None, True, None
        while has_more:
            body = {"access_token": access_token, "count": 500}
            if cursor:
                body["cursor"] = cursor
            page = _post("/transactions/sync", body)
            added += page["added"]
            cursor, has_more = page["next_cursor"], page["has_more"]
            status = page.get("transactions_update_status")
        if status == "HISTORICAL_UPDATE_COMPLETE" or time.time() > deadline:
            return added
        time.sleep(3)


def to_rows(transactions: list, account_ids=None) -> pd.DataFrame:
    """Plaid amounts are positive for money out; the app uses negative for spending."""
    rows = []
    for t in transactions:
        if t.get("pending") or (account_ids is not None and t["account_id"] not in account_ids):
            continue
        primary = (t.get("personal_finance_category") or {}).get("primary") or "OTHER"
        name = t.get("merchant_name") or t.get("name") or ""
        amount = -float(t["amount"])
        if amount > 0:  # money in: keep paychecks only
            if primary != "INCOME" and "payroll" not in (t.get("name") or "").lower():
                continue
            if primary in SKIP_INFLOWS or amount < 1:
                continue
            category = "Income"
        else:
            category = primary.replace("_", " ").capitalize()
        rows.append({"date": pd.Timestamp(t["date"]), "description": name,
                     "category": category, "amount": amount})
    return pd.DataFrame(rows, columns=["date", "description", "category", "amount"])


def extend_history(df: pd.DataFrame, months: int = HISTORY_MONTHS, sd: float = SPEND_SD,
                   seed: int = 0) -> pd.DataFrame:
    """Extend about one month of transactions back to `months` months (see module docstring)."""
    rng = np.random.default_rng(seed)
    income = df[df["category"] == "Income"]
    spend = df[df["category"] != "Income"]
    if income.empty:
        raise ValueError("No paychecks found in the test bank's transactions.")
    start = df["date"].max() - pd.DateOffset(months=months + 1)

    parts = [spend]
    for k in range(1, months + 2):
        shifted = spend.copy()
        shifted["date"] = shifted["date"] - pd.DateOffset(months=k)
        factors = {c: max(rng.normal(1.0, sd), 0.0) for c in spend["category"].unique()}
        shifted["amount"] = shifted["amount"] * shifted["category"].map(factors)
        parts.append(shifted)

    pay_dates = income["date"].sort_values()
    gap = int(round(pay_dates.diff().dt.days.median())) if len(pay_dates) > 1 else 14
    pay = float(income["amount"].mean())
    d, earlier = pay_dates.iloc[0] - pd.Timedelta(days=gap), []
    while d > start:
        earlier.append({"date": d, "description": income["description"].iloc[0],
                        "category": "Income", "amount": pay})
        d -= pd.Timedelta(days=gap)
    parts += [income, pd.DataFrame(earlier)]

    out = pd.concat(parts, ignore_index=True)
    # Keep whole calendar months only, so partial first and last months don't skew the trend
    month = out["date"].dt.to_period("M")
    out = out[(month > start.to_period("M")) & (month < df["date"].max().to_period("M"))]
    out["amount"] = out["amount"].round(2)
    return out.sort_values("date")


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    df = df.copy()
    df["date"] = df["date"].dt.date.astype(str)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


def fetch_sandbox_csv() -> bytes:
    token = _connect_sandbox_item()
    rows = to_rows(_sync_transactions(token), _checking_account_ids(token))
    return to_csv_bytes(extend_history(rows))
