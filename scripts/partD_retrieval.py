import json
import os

import pandas as pd

from src.report import md_table
from src.retrieval import dense_search, embedder_name, reranker_name, retrieve

# ---------- out-of-scope questions (written once; edit the file if you want your own wording) ----------
OOS_PATH = "data/oos_questions.json"
if not os.path.exists(OOS_PATH):
    oos = [
        {"question": "Do you deliver to London?", "type": "near-domain"},
        {"question": "How much does a Gold membership cost per year?", "type": "near-domain"},
        {"question": "Can I schedule an order for tomorrow morning?", "type": "near-domain"},
        {"question": "Can I tip my delivery rider through the app?", "type": "near-domain"},
        {"question": "What is the capital of France?", "type": "far-domain"},
        {"question": "Who won the last cricket world cup?", "type": "far-domain"},
        {"question": "How do I bake a chocolate cake?", "type": "far-domain"},
        {"question": "What is the speed of light?", "type": "far-domain"},
    ]
    json.dump(oos, open(OOS_PATH, "w"), indent=1)
oos = json.load(open(OOS_PATH))
assert sum(q["type"] == "near-domain" for q in oos) >= 3 and sum(q["type"] == "far-domain" for q in oos) >= 3
assert len(oos) == 8

golden = json.load(open("data/golden_set.json"))
METHODS = [("dense", "(a) dense"), ("bm25", "(b) BM25"), ("hybrid", "(c) hybrid RRF"), ("rerank", "(d) re-ranked")]
print("embedder:", embedder_name(), "| cross-encoder:", reranker_name())


def rank_of(expected, results):
    ids = [d for d, _ in results]
    return ids.index(expected) + 1 if expected in ids else None


rows, ranks = [], {m: [] for m, _ in METHODS}
for g in golden:
    row = {"question": g["question"], "expected": g["expected_doc_id"]}
    for m, label in METHODS:
        r = rank_of(g["expected_doc_id"], retrieve(g["question"], m, 10))
        ranks[m].append(r)
        row[label] = r if r else "miss"
    rows.append(row)
rank_table = pd.DataFrame(rows)

metrics = []
for m, label in METHODS:
    rr = ranks[m]
    metrics.append({
        "retriever": label,
        "hit_rate_at_3": round(sum(1 for r in rr if r and r <= 3) / len(rr), 4),
        "MRR": round(sum(1 / r if r else 0 for r in rr) / len(rr), 4),
    })
metrics_table = pd.DataFrame(metrics)
print(rank_table.drop(columns=["question"]).to_string(index=False))
print(metrics_table.to_string(index=False))

# questions where some retriever places the expected document outside the top 3
print("\nQuestions with a rank outside the top 3 for at least one retriever:")
for g, i in zip(golden, range(len(golden))):
    worst = [(label, ranks[m][i]) for m, label in METHODS if not ranks[m][i] or ranks[m][i] > 3]
    if worst:
        print("-", g["question"], "| expected", g["expected_doc_id"], "|", [(l, r if r else "miss") for l, r in worst])

# best retriever by MRR, then hit rate at 3, then the order hybrid, rerank, dense, bm25
pref = ["hybrid", "rerank", "dense", "bm25"]
score = {m: (metrics[i]["MRR"], metrics[i]["hit_rate_at_3"]) for i, (m, _) in enumerate(METHODS)}
best = sorted(score, key=lambda m: (-score[m][0], -score[m][1], pref.index(m)))[0]
json.dump({"method": best}, open("experiments/best_retriever.json", "w"))
print("best retriever:", best)

# ---------- similarity-threshold guardrail sweep (dense top-1 similarity from the cosine Chroma collection) ----------
top_sim_golden = [dense_search(g["question"], 1)[0][1] for g in golden]
top_sim_oos = [dense_search(q["question"], 1)[0][1] for q in oos]
sweep = []
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    answered = sum(s >= t for s in top_sim_golden)
    refused = sum(s < t for s in top_sim_oos)
    sweep.append({
        "threshold": t,
        "golden_answered": f"{answered}/16 ({answered / 16:.0%})",
        "out_of_scope_refused": f"{refused}/8 ({refused / 8:.0%})",
        "combined_correct": round((answered + refused) / 24, 4),
    })
sweep_table = pd.DataFrame(sweep)
chosen = float(sweep_table.sort_values(["combined_correct", "threshold"], ascending=[False, True]).iloc[0]["threshold"])
json.dump({"threshold": chosen}, open("experiments/guard_threshold.json", "w"))
print(sweep_table.to_string(index=False))
print("chosen threshold (highest combined rate, ties to the lower threshold):", chosen)
print("top dense similarity, golden min/max:", round(min(top_sim_golden), 3), round(max(top_sim_golden), 3),
      "| out-of-scope min/max:", round(min(top_sim_oos), 3), round(max(top_sim_oos), 3))

frag = ["## 3. Retrieval strategies (16 golden questions; rank of the expected document in the top 10, or miss)\n"]
frag.append(f"Embedder: {embedder_name()}. BM25 tokens: re.findall('[a-z0-9]+') on the lower-cased '<doc_id>: <text>' string, positive scores only. "
            f"Hybrid: reciprocal rank fusion with k = 60 over the top 10 of dense and BM25. Re-ranker: {reranker_name()}.\n")
frag.append(md_table(rank_table) + "\n")
frag.append(md_table(metrics_table) + "\n")
frag.append(f"Best retriever by MRR (ties: hit rate at 3, then hybrid, re-ranked, dense, BM25): {best}.\n")
frag.append("## 4. Similarity-threshold guardrail sweep\n")
frag.append("If the top dense cosine similarity (1 - distance) is below the threshold, the assistant returns the fixed refusal sentence without generating. "
            "Out-of-scope questions are in data/oos_questions.json (4 near-domain, 4 far-domain).\n")
frag.append(md_table(sweep_table) + "\n")
frag.append(f"Chosen threshold: {chosen} (highest combined rate; ties go to the lower threshold).\n")
with open("reports/partD_c_retrieval.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))
print("wrote reports/partD_c_retrieval.md, experiments/best_retriever.json, experiments/guard_threshold.json, data/oos_questions.json")