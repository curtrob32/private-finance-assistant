"""AkashML client: parses questions and explains results. Never does the math."""

import json
import os
import re
from datetime import date

AKASHML_BASE_URL = os.getenv("AKASHML_BASE_URL", "https://api.akashml.com/v1")
AKASHML_MODEL = os.getenv("AKASHML_MODEL", "deepseek-ai/DeepSeek-V3.1")

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}


def _client():
    key = os.getenv("AKASHML_API_KEY")
    if not key:
        return None
    from openai import OpenAI
    return OpenAI(api_key=key, base_url=AKASHML_BASE_URL)


def available() -> bool:
    return bool(os.getenv("AKASHML_API_KEY"))


def _month_offset(month_num: int, first_forecast_month) -> int:
    """Offset of a calendar month from the first forecast month (Period)."""
    offset = (month_num - first_forecast_month.month) % 12
    return offset


def parse_question_rules(text: str, first_forecast_month):
    """Fallback parser: dollar amount, month name, and a short label."""
    amount = None
    m = re.search(r"\$?\s*([\d,]+(?:\.\d+)?)\s*(k)?", text.lower())
    if m:
        amount = float(m.group(1).replace(",", ""))
        if m.group(2):
            amount *= 1000
    month = None
    for name, num in MONTHS.items():
        if name in text.lower() or re.search(rf"\b{name[:3]}\b", text.lower()):
            month = _month_offset(num, first_forecast_month)
            break
    if "next month" in text.lower():
        today = date.today()
        current = (first_forecast_month.year, first_forecast_month.month) == (today.year, today.month)
        month = 1 if current else 0
    label = "purchase"
    lm = re.search(r"\b(?:a|an|the|on)\s+(?:\$?[\d,\.]+k?\s+)?([a-z][a-z ]{2,30}?)(?:\s+in\b|\s+for\b|\s+next\b|\s+this\b|\?|$)", text.lower())
    if lm:
        label = lm.group(1).strip()
    return {"amount": amount, "month_offset": month if month is not None else 0, "item": label}


def parse_question(text: str, first_forecast_month):
    client = _client()
    if client is None:
        return parse_question_rules(text, first_forecast_month), "rules"
    months = [(first_forecast_month + i).strftime("%B %Y") for i in range(12)]
    prompt = (
        "Extract the purchase from this personal finance question. "
        f"The forecast months are, in order: {months}. Today is {date.today().isoformat()}. "
        'Reply with JSON only: {"item": short label, "amount": number in USD, '
        '"month_offset": index into the forecast months (0 if not stated)}.\n\n'
        f"Question: {text}"
    )
    try:
        resp = client.chat.completions.create(
            model=AKASHML_MODEL, temperature=0,
            messages=[{"role": "user", "content": prompt}], max_tokens=150)
        raw = resp.choices[0].message.content
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        return {"item": str(data.get("item") or "purchase"),
                "amount": float(data["amount"]),
                "month_offset": max(0, min(11, int(data.get("month_offset", 0))))}, "akashml"
    except Exception:
        return parse_question_rules(text, first_forecast_month), "rules"


def _template_explanation(r: dict) -> str:
    lines = [f"**{r['verdict']}.** Spending ${r['amount']:,.0f} on {r['item']} in {r['month']} "
             f"leaves a {r['prob_stays_above_floor']:.0%} chance your balance stays above your "
             f"${r['emergency_floor']:,.0f} emergency floor for the rest of the year."]
    lines.append(f"In a bad-case month (10th percentile) your lowest balance would be about "
                 f"${r['worst_case_balance_10th_pct']:,.0f}.")
    if r["goal_delay_months"]:
        lines.append(f"It pushes your {r['goal_name'].lower()} from {r['goal_month_without_purchase']} "
                     f"to {r['goal_month_with_purchase']}.")
    if r["earliest_comfortable_month"]:
        lines.append(f"Waiting until {r['earliest_comfortable_month']} would make it comfortable.")
    return " ".join(lines)


def explain(question: str, result: dict, insights: list):
    """Plain-English explanation of numbers computed in finance.py."""
    facts = {k: v for k, v in result.items() if not k.startswith("_")}
    client = _client()
    if client is None:
        return _template_explanation(facts), "template"
    system = (
        "You are a careful personal finance assistant. Explain the computed results to the user "
        "in 3 to 5 short sentences. Use ONLY the numbers provided; do not calculate new numbers "
        "or invent any. Mention the verdict, the chance of staying above the emergency floor, "
        "the effect on their savings goal, and a better month if one is given. Be direct and "
        "friendly. No investment advice. Do not use em dashes."
    )
    user = json.dumps({"question": question, "computed_results": facts,
                       "recent_spending_changes": insights}, default=str)
    try:
        resp = client.chat.completions.create(
            model=AKASHML_MODEL, temperature=0.3, max_tokens=300,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return resp.choices[0].message.content.strip(), "akashml"
    except Exception as e:
        return _template_explanation(facts) + f"\n\n_(AkashML unavailable: {type(e).__name__})_", "template"
