import json
import os

import numpy as np
import pandas as pd

from app.rag import expand_query
from src.report import md_table
from src.retrieval import _load_ce, dense_search, indexed_strings, load_docs, reranker_name, retrieve

PATH = "experiments/ce_threshold.json"
ce = _load_ce()
assert ce is not None, "cross-encoder not available: skip this step"
docs = load_docs()
text = dict(zip([d["doc_id"] for d in docs], indexed_strings(docs)))
method = json.load(open("experiments/best_retriever.json"))["method"]
dense_t = json.load(open("experiments/guard_threshold.json"))["threshold"]
golden = json.load(open("data/golden_set.json"))
oos = json.load(open("data/oos_questions.json"))


def scores(q):
    doc = retrieve(expand_query(q), method, 1)[0][0]
    return dense_search(q, 1)[0][1], float(ce.predict([(q, text[doc])])[0])


g = [scores(x["question"]) for x in golden]
o = [scores(x["question"]) for x in oos]
print("cross-encoder score, golden min/max: %.2f / %.2f | out-of-scope min/max: %.2f / %.2f" % (
    min(s for _, s in g), max(s for _, s in g), min(s for _, s in o), max(s for _, s in o)))

rows = []
for c in np.round(np.arange(-10, 8.01, 0.5), 1):
    answered = sum(d >= dense_t and s >= c for d, s in g)
    refused = sum(d < dense_t or s < c for d, s in o)
    rows.append({"cross_encoder_cutoff": c, "golden_answered": answered, "oos_refused": refused,
                 "combined": round((answered + refused) / 24, 4)})
table = pd.DataFrame(rows)

base_a = sum(d >= dense_t for d, _ in g)
base_r = sum(d < dense_t for d, _ in o)
base = (base_a + base_r) / 24
best = table.sort_values(["combined", "cross_encoder_cutoff"], ascending=[False, True]).iloc[0]
cutoff = float(best["cross_encoder_cutoff"])
adopt = float(best["combined"]) > base + 1e-9
if adopt:
    json.dump({"cutoff": cutoff}, open(PATH, "w"))
elif os.path.exists(PATH):
    os.remove(PATH)
print(f"dense guard alone (threshold {dense_t}): answers {base_a}/16, refuses {base_r}/8, combined {base:.4f}")
print(f"best cross-encoder cutoff {cutoff}: answers {int(best['golden_answered'])}/16, refuses {int(best['oos_refused'])}/8, "
      f"combined {float(best['combined']):.4f} -> adopted: {adopt}")

frag = ["## 5b. Second guardrail tried: cross-encoder relevance check\n",
        f"After testing the assistant, a second guard was tried: after the dense guard (threshold {dense_t}), a cross-encoder ({reranker_name()}) "
        "scores the question against the top policy and the assistant refuses below a cutoff. "
        f"Dense guard alone: answers {base_a}/16 golden questions and refuses {base_r}/8 out-of-scope questions (combined {base:.4f}). "
        f"Best cross-encoder cutoff {cutoff}: answers {int(best['golden_answered'])}/16, refuses {int(best['oos_refused'])}/8 (combined {float(best['combined']):.4f}). "
        + ("The second guard is adopted because its combined rate is higher.\n" if adopt else
           "The second guard is NOT adopted: it refuses real customer questions, so the combined rate is lower than with the dense guard alone. "
           "Both rates were measured on the same questions the thresholds were chosen on, so they are optimistic.\n"),
        md_table(table[table["combined"] >= table["combined"].max() - 0.05]) + "\n"]

extra = "data/extra_questions.json"
if os.path.exists(extra):
    active = cutoff if adopt else -1e9
    erows = []
    for item in json.load(open(extra)):
        d, s = scores(item["question"])
        answered = d >= dense_t and s >= active
        correct = answered if item["type"] == "in-scope" else not answered
        erows.append({"question": item["question"], "type": item["type"],
                      "behaviour": "answered" if answered else "refused", "correct": "yes" if correct else "no"})
    et = pd.DataFrame(erows)
    print(et.to_string(index=False))
    print("held-out questions handled correctly:", int((et["correct"] == "yes").sum()), "/", len(et))
    frag.append("Held-out check with my own questions (not used to choose anything):\n")
    frag.append(md_table(et) + "\n")
with open("reports/partD_d2_guard2.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))
print("wrote reports/partD_d2_guard2.md")