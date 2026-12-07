import random

import pandas as pd

from app.llm import MODEL_NAME, llm_available
from app.triage import LABELS, classify_ticket, load_prompt
from src.report import md_table

tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)
assert len(sample) == 100
eval_texts = set(sample["text"])
backend = f"local model {MODEL_NAME}" if llm_available() else "deterministic keyword stub"
print("backend:", backend)

# ---------- prompts ----------
HEAD = (
    "You are a customer-support triage assistant for a food-delivery app.\n"
    "Task: read the customer ticket and decide which single category it belongs to.\n"
    "Allowed labels: " + ", ".join(LABELS) + ".\n"
    "Constraints: choose exactly one label from the list, never invent a new label, and add no explanation.\n"
    'Output format: reply with JSON only, with one key, for example {"category": "refund"}.\n'
)
zero_shot = HEAD + "\nTicket: {ticket}\nAnswer:"

rng = random.Random(42)
examples = []
for label in LABELS:
    unused = sorted(set(tickets.loc[tickets["category"] == label, "text"]) - eval_texts)
    assert len(unused) >= 11, f"fewer than 11 unused texts for {label}"
    text = rng.choice(unused)
    assert text not in eval_texts, "few-shot example appears in the evaluation sample"
    examples.append((text, label))
shots = "\n".join(f'Ticket: {t}\nAnswer: {{"category": "{l}"}}\n' for t, l in examples)
few_shot = HEAD + "\nWorked examples:\n" + shots + "\nNow classify this ticket.\nTicket: {ticket}\nAnswer:"
print("few-shot examples are text-disjoint from the 100 evaluation tickets:", all(t not in eval_texts for t, _ in examples))

with open("prompts/triage_zero_shot.txt", "w", encoding="utf-8") as f:
    f.write(zero_shot)
with open("prompts/triage_few_shot.txt", "w", encoding="utf-8") as f:
    f.write(few_shot)


# ---------- evaluation ----------
def evaluate(path):
    prompt = load_prompt(path)
    truth = sample["category"].tolist()
    cache, preds = {}, []
    for n, t in enumerate(sample["text"], start=1):
        if t not in cache:
            cache[t] = classify_ticket(t, prompt)
        preds.append(cache[t])
        if n % 10 == 0:
            print(f"  {n}/100 tickets done", flush=True)
    correct = sum(p == t for p, t in zip(preds, truth))
    invalid = sum(p is None for p in preds)
    per_class = []
    for label in LABELS:
        tp = sum(p == label and t == label for p, t in zip(preds, truth))
        predicted = sum(p == label for p in preds)
        actual = sum(t == label for t in truth)
        per_class.append({
            "label": label,
            "precision": round(tp / predicted, 3) if predicted else 0.0,
            "recall": round(tp / actual, 3) if actual else 0.0,
            "support": actual,
        })
    conf = pd.DataFrame(0, index=LABELS, columns=LABELS)
    for p, t in zip(preds, truth):
        if p in LABELS:
            conf.loc[t, p] += 1
    conf = conf.reset_index().rename(columns={"index": "true \\ predicted"})
    return correct / len(truth), invalid / len(truth), pd.DataFrame(per_class), conf


frag = ["## 1. Ticket triage (100 tickets drawn with tickets.sample(100, random_state=42))\n"]
frag.append(f"Backend: {backend}. Greedy decoding (do_sample=False). Unparsable or invalid outputs count as errors.\n")
frag.append("Few-shot examples (text-disjoint from the evaluation sample, asserted in the script):\n")
frag.append(md_table(pd.DataFrame(examples, columns=["ticket text", "label"])) + "\n")
for name, path in [("zero-shot", "prompts/triage_zero_shot.txt"), ("few-shot", "prompts/triage_few_shot.txt")]:
    acc, inv, per_class, conf = evaluate(path)
    print(f"{name}: accuracy {acc:.2f} | invalid-output rate {inv:.2f}")
    print(per_class.to_string(index=False))
    frag.append(f"### {name}: accuracy {acc:.2f}, invalid-output rate {inv:.2f}\n")
    frag.append(md_table(per_class) + "\n")
    frag.append("Confusion matrix (rows = true label, columns = predicted label; invalid outputs are not in the matrix):\n")
    frag.append(md_table(conf) + "\n")

with open("reports/partD_a_triage.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))
print("wrote prompts/triage_zero_shot.txt, prompts/triage_few_shot.txt and reports/partD_a_triage.md")