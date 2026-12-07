import json
import re

from app.llm import chat, llm_available

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

STUB_RULES = [
    ("payment_failure", ["deducted", "debited", "charged", "payment failed", "declined"]),
    ("account", ["log in", "delete my account", "phone number", "otp", "saved address"]),
    ("wrong_item", ["different dish", "missing", "wrong", "someone else"]),
    ("food_quality", ["cold", "stale", "smelled", "hair", "soggy", "undercooked", "oily", "poor quality"]),
    ("refund", ["refund", "money back", "reimbursement"]),
    ("delivery_delay", ["late", "rider", "waiting", "delivery time", "after an hour"]),
]


def load_prompt(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def stub_classify(text):
    t = text.lower()
    for label, words in STUB_RULES:
        if any(w in t for w in words):
            return label
    return None


def parse_label(raw):
    match = re.search(r"\{.*?\}", raw or "", re.S)
    if not match:
        return None
    try:
        label = str(json.loads(match.group(0))["category"]).strip().lower()
    except Exception:
        return None
    return label if label in LABELS else None


def classify_ticket(text, prompt):
    """Return one of the six labels, or None when the output is unparsable or invalid."""
    if not llm_available():
        return stub_classify(text)
    raw = chat(prompt.replace("{ticket}", text), max_new_tokens=20)
    return parse_label(raw)