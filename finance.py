"""Cash flow forecasting and affordability engine.

All arithmetic lives here. The language model never calculates anything;
it only explains the numbers this module produces.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


@dataclass
class Profile:
    checking_balance: float = 3800.0      # current balance
    emergency_floor: float = 2500.0       # balance you never want to drop below
    goal_name: str = "Car down payment"
    goal_target: float = 7000.0
    goal_saved: float = 1500.0
    upcoming: list = field(default_factory=list)  # [(month_offset, amount, label)]


def load_transactions(path_or_buffer) -> pd.DataFrame:
    df = pd.read_csv(path_or_buffer)
    required = {"date", "description", "category", "amount"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")
    df["date"] = pd.to_datetime(df["date"])
    df["amount"] = pd.to_numeric(df["amount"])
    df["month"] = df["date"].dt.to_period("M")
    return df


def monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    """Months x categories. Income positive, spending positive (as a cost)."""
    table = df.pivot_table(index="month", columns="category", values="amount",
                           aggfunc="sum", fill_value=0.0)
    spend_cols = [c for c in table.columns if c != "Income"]
    table[spend_cols] = -table[spend_cols]
    return table.sort_index()


def _paydays_per_month(df: pd.DataFrame, future_months: pd.PeriodIndex):
    """Count paydays in past and future months from the detected pay cycle."""
    pay = df.loc[df["category"] == "Income", "date"].sort_values()
    past = pay.dt.to_period("M").value_counts()
    gap = int(round(pay.diff().dt.days.median())) if len(pay) > 2 else 14
    upcoming, d = [], pay.iloc[-1]
    last = future_months[-1].end_time
    while d <= last:
        d += pd.Timedelta(days=gap)
        upcoming.append(d.to_period("M"))
    future = pd.Series(upcoming).value_counts()
    return past, future.reindex(future_months, fill_value=0), gap


@dataclass
class Forecaster:
    """Per-category regression plus bootstrapped residuals for Monte Carlo paths."""
    models: dict
    residuals: dict
    history: pd.DataFrame
    future_paydays: pd.Series
    future_months: pd.PeriodIndex
    n_hist: int
    pay_gap: int

    @staticmethod
    def _features(month_index, months, paydays=None):
        holiday = np.array([1.0 if m.month in (11, 12) else 0.0 for m in months])
        cols = [month_index, holiday]
        if paydays is not None:
            cols.append(paydays)
        return np.column_stack(cols)

    @classmethod
    def fit(cls, df: pd.DataFrame, horizon: int = 12):
        hist = monthly_table(df)
        n = len(hist)
        t = np.arange(n, dtype=float)
        future_months = pd.period_range(hist.index[-1] + 1, periods=horizon, freq="M")
        past_pay, future_pay, gap = _paydays_per_month(df, future_months)
        past_pay = past_pay.reindex(hist.index, fill_value=0).to_numpy(float)

        models, residuals = {}, {}
        for col in hist.columns:
            y = hist[col].to_numpy(float)
            X = cls._features(t, hist.index, past_pay if col == "Income" else None)
            model = LinearRegression().fit(X, y)
            models[col] = model
            residuals[col] = y - model.predict(X)
        return cls(models, residuals, hist, future_pay, future_months, n, gap)

    def simulate(self, profile: Profile, n_paths: int = 3000, extra=None, seed: int = 0):
        """Return balance paths, shape (n_paths, horizon), after each month's cash flow."""
        rng = np.random.default_rng(seed)
        h = len(self.future_months)
        t = np.arange(self.n_hist, self.n_hist + h, dtype=float)
        net = np.zeros((n_paths, h))
        for col, model in self.models.items():
            pay = self.future_paydays.to_numpy(float) if col == "Income" else None
            mean = model.predict(self._features(t, self.future_months, pay))
            shocks = rng.choice(self.residuals[col], size=(n_paths, h), replace=True)
            values = np.maximum(mean + shocks, 0.0)
            net += values if col == "Income" else -values
        for offset, amount, _ in list(profile.upcoming) + (extra or []):
            if 0 <= offset < h:
                net[:, offset] -= amount
        return profile.checking_balance + np.cumsum(net, axis=1)

    def expected_monthly(self):
        """Mean forecast per category for the next 12 months (for display)."""
        h = len(self.future_months)
        t = np.arange(self.n_hist, self.n_hist + h, dtype=float)
        out = {}
        for col, model in self.models.items():
            pay = self.future_paydays.to_numpy(float) if col == "Income" else None
            out[col] = np.maximum(model.predict(self._features(t, self.future_months, pay)), 0)
        return pd.DataFrame(out, index=self.future_months.astype(str))


def _goal_month(paths, profile: Profile):
    """First month where the median amount above the floor covers the remaining goal."""
    remaining = max(profile.goal_target - profile.goal_saved, 0.0)
    cushion = np.median(paths, axis=0) - profile.emergency_floor
    hits = np.nonzero(cushion >= remaining)[0]
    return int(hits[0]) if len(hits) else None


def affordability(fc: Forecaster, profile: Profile, amount: float, month_offset: int,
                  label: str = "purchase"):
    """Compare the forecast with and without a purchase. Returns plain numbers only."""
    base = fc.simulate(profile, seed=1)
    with_buy = fc.simulate(profile, extra=[(month_offset, amount, label)], seed=1)
    floor = profile.emergency_floor
    window = slice(month_offset, None)

    prob_safe = float(np.mean(np.all(with_buy[:, window] >= floor, axis=1)))
    prob_safe_base = float(np.mean(np.all(base[:, window] >= floor, axis=1)))
    g_base, g_with = _goal_month(base, profile), _goal_month(with_buy, profile)
    months = [m.strftime("%B %Y") for m in fc.future_months]

    if prob_safe >= 0.90:
        verdict = "Comfortable"
    elif prob_safe >= 0.70:
        verdict = "Tight"
    else:
        verdict = "Risky"

    # Earliest month (from the requested month on) where the purchase is comfortable
    better = None
    if verdict != "Comfortable":
        for k in range(month_offset + 1, len(months)):
            alt = fc.simulate(profile, extra=[(k, amount, label)], seed=1)
            if np.mean(np.all(alt[:, k:] >= floor, axis=1)) >= 0.90:
                better = months[k]
                break

    return {
        "item": label,
        "amount": round(amount, 2),
        "month": months[month_offset],
        "verdict": verdict,
        "prob_stays_above_floor": round(prob_safe, 3),
        "prob_stays_above_floor_without_purchase": round(prob_safe_base, 3),
        "emergency_floor": floor,
        "median_balance_after_purchase_month": round(float(np.median(with_buy[:, month_offset])), 0),
        "worst_case_balance_10th_pct": round(float(np.percentile(with_buy[:, window].min(axis=1), 10)), 0),
        "goal_name": profile.goal_name,
        "goal_month_without_purchase": months[g_base] if g_base is not None else "beyond 12 months",
        "goal_month_with_purchase": months[g_with] if g_with is not None else "beyond 12 months",
        "goal_delay_months": (g_with - g_base) if (g_base is not None and g_with is not None) else None,
        "earliest_comfortable_month": better,
        "_paths_base": base,
        "_paths_with": with_buy,
    }


def spending_insights(df: pd.DataFrame) -> list:
    """Simple, verifiable observations: last 3 months vs prior average, by category."""
    table = monthly_table(df).drop(columns=["Income"], errors="ignore")
    if len(table) < 6:
        return []
    recent, prior = table.iloc[-3:].mean(), table.iloc[:-3].mean()
    notes = []
    for cat in table.columns:
        if cat in ("Travel",) or prior[cat] <= 25:
            continue
        change = (recent[cat] - prior[cat]) / prior[cat]
        if abs(change) >= 0.15:
            notes.append({"category": cat, "recent_avg": float(round(recent[cat], 0)),
                          "prior_avg": float(round(prior[cat], 0)),
                          "change_pct": int(round(100 * change))})
    return sorted(notes, key=lambda n: -abs(n["change_pct"]))
