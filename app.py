"""Private Finance Assistant: ask 'Can I afford it?' about your own finances.

Runs on Akash Network. The forecast and all arithmetic run in this app;
an open-source model on AkashML only reads the question and explains the results.
"""

import os
import subprocess
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import finance as f
import llm
import plaid_bank

st.set_page_config(page_title="Private Finance Assistant", page_icon="💵", layout="wide")


@st.cache_data
def load(data_bytes):
    import io
    return f.load_transactions(io.BytesIO(data_bytes))


# ---------- Sidebar: your profile ----------
st.sidebar.header("Your profile")
upload = st.sidebar.file_uploader("Transactions CSV (date, description, category, amount)",
                                  type="csv")
if plaid_bank.available():
    if st.sidebar.button("Connect a test bank (Plaid Sandbox)"):
        try:
            with st.spinner("Connecting to Plaid Sandbox..."):
                bank_bytes = plaid_bank.fetch_sandbox_csv()
                f.Forecaster.fit(load(bank_bytes))  # make sure the forecast can use it
                st.session_state["bank_bytes"] = bank_bytes
        except Exception as e:
            st.sidebar.error(f"Bank connection failed: {e}")
    if "bank_bytes" in st.session_state and st.sidebar.button("Disconnect bank"):
        del st.session_state["bank_bytes"]

if upload is None and "bank_bytes" in st.session_state:
    st.sidebar.caption("Using a Plaid Sandbox test bank (not a real account). Test banks only have "
                       "30 days of transactions, so earlier months assume spending is normally "
                       f"distributed around that month (±{plaid_bank.SPEND_SD:.0%}).")
    data_bytes = st.session_state["bank_bytes"]
elif upload is None:
    st.sidebar.caption("Using sample data for a fictional recent graduate.")
    if not os.path.exists("sample_transactions.csv"):
        subprocess.run([sys.executable, "make_sample_data.py"], check=True)
    data_bytes = open("sample_transactions.csv", "rb").read()
else:
    data_bytes = upload.getvalue()

try:
    df = load(data_bytes)
except ValueError as e:
    st.error(str(e))
    st.stop()

profile = f.Profile(
    checking_balance=st.sidebar.number_input("Current checking balance ($)", 0.0, 1e7, 3800.0, 100.0),
    emergency_floor=st.sidebar.number_input("Emergency floor: never go below ($)", 0.0, 1e7, 2500.0, 100.0),
    goal_name=st.sidebar.text_input("Savings goal", "Car down payment"),
    goal_target=st.sidebar.number_input("Goal amount ($)", 0.0, 1e7, 7000.0, 100.0),
    goal_saved=st.sidebar.number_input("Already saved toward goal ($)", 0.0, 1e7, 1500.0, 100.0),
)

st.sidebar.divider()
if llm.available():
    st.sidebar.success(f"AkashML connected\n\nModel: `{llm.AKASHML_MODEL}`")
else:
    st.sidebar.info("AkashML key not set. Using built-in parsing and template explanations.")

fc = f.Forecaster.fit(df)
insights = f.spending_insights(df)

st.title("💵 Private Finance Assistant")
st.caption("Ask whether you can afford something. A Monte Carlo cash flow forecast does the math; "
           "an open-source model on AkashML explains it. Hosted on Akash Network.")

tab_ask, tab_forecast, tab_spend, tab_how = st.tabs(
    ["Can I afford it?", "12-month forecast", "Spending", "How it works"])


def fan_chart(paths_base, paths_with, months, floor):
    rows = []
    for name, paths in [("Without purchase", paths_base), ("With purchase", paths_with)]:
        if paths is None:
            continue
        p10, p50, p90 = np.percentile(paths, [10, 50, 90], axis=0)
        for i, m in enumerate(months):
            rows.append({"month": m, "scenario": name, "p10": p10[i], "p50": p50[i], "p90": p90[i]})
    data = pd.DataFrame(rows)
    x = alt.X("month:N", sort=list(months), title=None)
    band = alt.Chart(data).mark_area(opacity=0.18).encode(
        x=x, y=alt.Y("p10:Q", title="Projected balance ($)"), y2="p90:Q", color="scenario:N")
    line = alt.Chart(data).mark_line(point=True).encode(x=x, y="p50:Q", color="scenario:N")
    rule = alt.Chart(pd.DataFrame({"floor": [floor]})).mark_rule(
        strokeDash=[6, 4], color="#b4492a").encode(y="floor:Q")
    return (band + line + rule).properties(height=340)


months_label = [m.strftime("%b %Y") for m in fc.future_months]

with tab_ask:
    q = st.text_input("Ask a question", "Can I afford a $1,500 trip in March?")
    with st.expander("Or set the details manually"):
        manual = st.checkbox("Use these instead of my question")
        m_amount = st.number_input("Amount ($)", 0.0, 1e7, 1500.0, 50.0)
        m_month = st.selectbox("Month", range(12), format_func=lambda i: months_label[i])
        m_item = st.text_input("What is it?", "trip")

    if st.button("Check", type="primary"):
        if manual:
            parsed, source = {"amount": m_amount, "month_offset": m_month, "item": m_item}, "manual"
        else:
            with st.spinner("Reading your question..."):
                parsed, source = llm.parse_question(q, fc.future_months[0])
        if not parsed.get("amount"):
            st.warning("I couldn't find a dollar amount. Try something like 'Can I afford $800 in April?'")
            st.stop()

        result = f.affordability(fc, profile, parsed["amount"], parsed["month_offset"], parsed["item"])
        color = {"Comfortable": "green", "Tight": "orange", "Risky": "red"}[result["verdict"]]
        st.markdown(f"### :{color}[{result['verdict']}]  ·  ${result['amount']:,.0f} for "
                    f"{result['item']} in {result['month']}")

        c1, c2, c3 = st.columns(3)
        c1.metric("Chance you stay above your floor", f"{result['prob_stays_above_floor']:.0%}")
        c2.metric("Bad-case lowest balance (10th pct)", f"${result['worst_case_balance_10th_pct']:,.0f}")
        delay = result["goal_delay_months"]
        c3.metric(f"{profile.goal_name} reached", result["goal_month_with_purchase"],
                  delta=f"{delay} month delay" if delay else "no delay",
                  delta_color="inverse" if delay else "off")

        with st.spinner("Writing the explanation..."):
            text, how = llm.explain(q if not manual else f"Can I afford ${m_amount:,.0f} for {m_item}?",
                                    result, insights)
        st.info(text)
        st.caption(f"Question read by: {source} · Explanation by: "
                   f"{'AkashML (' + llm.AKASHML_MODEL + ')' if how == 'akashml' else 'built-in template'}"
                   " · All numbers come from the forecast, not the language model.")
        st.altair_chart(fan_chart(result["_paths_base"], result["_paths_with"], months_label,
                                  profile.emergency_floor), width='stretch')
        st.caption("Shaded bands show the 10th to 90th percentile of 3,000 simulated paths. "
                   "Dashed line is your emergency floor.")

with tab_forecast:
    base = fc.simulate(profile, seed=1)
    st.altair_chart(fan_chart(base, None, months_label, profile.emergency_floor),
                    width='stretch')
    exp = fc.expected_monthly()
    exp.index = months_label
    st.subheader("Expected monthly amounts by category")
    st.dataframe(exp.round(0), width='stretch')
    st.caption(f"Detected pay cycle: every {fc.pay_gap} days. Months with an extra paycheck "
               "are modeled explicitly.")

with tab_spend:
    table = f.monthly_table(df)
    spend = table.drop(columns=["Income"], errors="ignore")
    spend.index = spend.index.astype(str)
    long = spend.reset_index().melt(id_vars="month", var_name="category", value_name="spent")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("month:N", title=None), y=alt.Y("sum(spent):Q", title="Spending ($)"),
        color="category:N").properties(height=340), width='stretch')
    if insights:
        st.subheader("Recent changes (last 3 months vs. earlier average)")
        for n in insights:
            arrow = "up" if n["change_pct"] > 0 else "down"
            st.write(f"**{n['category']}** is {arrow} {abs(n['change_pct'])}%: "
                     f"${n['recent_avg']:,.0f}/month vs. ${n['prior_avg']:,.0f}.")

with tab_how:
    st.markdown("""
**How the answer is produced**

1. **Forecast.** For each spending category, a regression on your history (trend, holiday
   months, and paydays for income) gives an expected value for each of the next 12 months.
2. **Uncertainty.** The model's past errors are resampled to simulate 3,000 possible futures
   (a bootstrap Monte Carlo), so you see a range, not a single guess.
3. **The question.** The purchase is added to every simulated path. The app measures how often
   your balance stays above your emergency floor and how far your savings goal moves.
4. **The explanation.** An open-source language model on **AkashML** turns those numbers into
   plain English. It is told to use only the computed figures and never to do its own math,
   because language models are unreliable at arithmetic.

**Where your data goes**

- The app runs on **Akash Network** compute, deployed from Akash Console. Your CSV is processed
  in the app's memory and is not stored.
- When AkashML is enabled, your question and the computed summary (not your raw transactions)
  are sent to AkashML's managed API.
- For full control, the same open-source model can run on your own Akash GPU deployment, so
  nothing leaves infrastructure you rent. That is the next step for this project.

*Educational tool, not financial advice.*
""")
