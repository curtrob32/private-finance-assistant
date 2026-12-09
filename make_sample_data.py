"""Generate a synthetic 18-month transaction history for a fictional recent graduate.

All data is made up. Run: python make_sample_data.py
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
start, end = pd.Timestamp("2025-06-01"), pd.Timestamp("2026-11-30")
rows = []


def add(date, desc, category, amount):
    rows.append({"date": date.date().isoformat(), "description": desc,
                 "category": category, "amount": round(float(amount), 2)})


# Biweekly paychecks (positive), with a raise in March 2026
pay_day = pd.Timestamp("2025-06-06")
while pay_day <= end:
    net = 2150 if pay_day < pd.Timestamp("2026-03-01") else 2290
    add(pay_day, "Payroll deposit", "Income", net)
    pay_day += pd.Timedelta(days=14)

for month_start in pd.date_range(start, end, freq="MS"):
    m = month_start
    days_in_month = m.days_in_month
    add(m, "Rent", "Rent", -1650)
    add(m + pd.Timedelta(days=14), "Car payment", "Car", -310)
    add(m + pd.Timedelta(days=20), "Car insurance", "Car", -145)
    add(m + pd.Timedelta(days=4), "Student loan payment", "Loans", -380)
    add(m + pd.Timedelta(days=9), "Electric and internet", "Utilities",
        -(95 + 40 * (m.month in (1, 2, 7, 8)) + rng.normal(0, 8)))
    add(m + pd.Timedelta(days=11), "Phone plan", "Utilities", -55)
    for name, cost in [("Streaming service", -15.99), ("Music subscription", -10.99),
                       ("Gym membership", -35.00)]:
        add(m + pd.Timedelta(days=int(rng.integers(1, 27))), name, "Subscriptions", cost)

    # Groceries: 5-6 trips a month
    for _ in range(int(rng.integers(5, 7))):
        add(m + pd.Timedelta(days=int(rng.integers(0, days_in_month))), "Grocery store",
            "Groceries", -abs(rng.normal(68, 15)))
    # Dining out trends upward over time
    months_in = (m.year - start.year) * 12 + m.month - start.month
    for _ in range(int(rng.integers(6, 10))):
        add(m + pd.Timedelta(days=int(rng.integers(0, days_in_month))), "Restaurant",
            "Dining", -abs(rng.normal(28 + 0.9 * months_in, 9)))
    # Transportation
    for _ in range(int(rng.integers(3, 5))):
        add(m + pd.Timedelta(days=int(rng.integers(0, days_in_month))), "Gas and transit",
            "Transport", -abs(rng.normal(38, 10)))
    # Shopping, with holiday spikes
    holiday = 2.2 if m.month in (11, 12) else 1.0
    for _ in range(int(rng.integers(2, 5))):
        add(m + pd.Timedelta(days=int(rng.integers(0, days_in_month))), "Online shopping",
            "Shopping", -abs(rng.normal(55 * holiday, 20)))
    # Occasional travel
    if m.month in (7, 12, 3):
        add(m + pd.Timedelta(days=int(rng.integers(5, 20))), "Flight and hotel", "Travel",
            -abs(rng.normal(520, 120)))

df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
df.to_csv("sample_transactions.csv", index=False)
print(f"Wrote {len(df)} transactions")
