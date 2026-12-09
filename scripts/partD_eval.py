import json
import os

import numpy as np
import pandas as pd

from app.judge import DIMENSIONS, RUBRIC, judge
from app.rag import answer
from src.report import md_table
from src.retrieval import load_docs, retrieve

golden = json.load(open("data/golden_set.json"))
texts = {d["doc_id"]: d["text"] for d in load_docs()}
method = json.load(open("experiments/best_retriever.json"))["method"]
threshold = json.load(open("experiments/guard_threshold.json"))["threshold"]

with open("prompts/judge_rubric.txt", "w", encoding="utf-8") as f:
    f.write(RUBRIC)

rows, all_scores, answers, backend = [], [], [], ""
for g in golden:
    q, exp = g["question"], g["expected_doc_id"]
    ids = [d for d, _ in retrieve(q, method, 10)]
    rank = ids.index(exp) + 1 if exp in ids else None
    r = answer(q)
    context = texts[r["sources"][0]] if r["sources"] else ""
    scores, backend = judge(q, r["answer"], context, texts[exp])
    answers.append((q, exp, r["answer"], scores["accuracy"]["score"]))
    all_scores.append({d: scores[d]["score"] for d in DIMENSIONS})
    rows.append({
        "question": q, "expected": exp,
        "retrieval hit at 3": "yes" if rank and rank <= 3 else "no",
        "guardrail": "refused" if r["refused"] else "answered",
        "judge accuracy": scores["accuracy"]["score"],
    })
means = pd.DataFrame(all_scores).mean().round(2)
mean_table = pd.DataFrame({"dimension": DIMENSIONS, "mean_score_1_to_5": [means[d] for d in DIMENSIONS]})
component = pd.DataFrame(rows)
print("judge backend:", backend, "| retriever:", method, "| threshold:", threshold)
print(mean_table.to_string(index=False))
print(component.drop(columns=["question"]).to_string(index=False))
poor = component[component["judge accuracy"] <= 3]
print("answers with judge accuracy <= 3:", len(poor))

# ---------- human grading of 8 answers ----------
picked = list(range(0, 16, 2))
HUMAN = "docs/partD_human_scores.json"
if not os.path.exists(HUMAN):
    json.dump({str(i): None for i in picked}, open(HUMAN, "w"), indent=1)
human = json.load(open(HUMAN))
print("\nAnswers to grade yourself (accuracy 1 to 5):")
for i in picked:
    q, exp, ans, _ = answers[i]
    print(f"[{i}] Q: {q}\n     expected policy: {texts[exp]}\n     answer: {ans}")

frag = ["## 9. Evaluation of the assistant\n"]
frag.append(f"Judge: {backend}; rubric in prompts/judge_rubric.txt (five dimensions, each 1 to 5, JSON with a short reason). "
            f"Retriever: {method}; guardrail threshold: {threshold}.\n")
frag.append("Mean judge score per dimension over the 16 golden questions:\n")
frag.append(md_table(mean_table) + "\n")
frag.append("Component-wise failure table (retrieval hit at 3, guardrail outcome, judge accuracy), so each poor answer can be traced to the stage that failed:\n")
frag.append(md_table(component) + "\n")

if all(human.get(str(i)) is not None for i in picked):
    pairs = pd.DataFrame([{"question": answers[i][0], "my_score": human[str(i)], "judge_score": answers[i][3],
                           "abs_diff": abs(human[str(i)] - answers[i][3])} for i in picked])
    mad = float(pairs["abs_diff"].mean())
    within = float((pairs["abs_diff"] <= 1).mean())
    print(f"\nmean absolute difference human vs judge: {mad:.2f} | share within one point: {within:.0%}")
    frag.append("Human grading of 8 answers against the judge's accuracy score:\n")
    frag.append(md_table(pairs) + "\n")
    frag.append(f"Mean absolute difference: {mad:.2f}. Share within one point: {within:.0%}.\n")
else:
    print(f"\nFill in your 8 scores (numbers 1 to 5) in {HUMAN}, then run this script again.")
with open("reports/partD_f_eval.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))

# ---------- assemble the full Part D report ----------
parts = ["# Part D: support assistant\n"]
for name in ["a_triage", "b_index", "c_retrieval", "d_answers", "e_guards", "f_eval"]:
    path = f"reports/partD_{name}.md"
    if os.path.exists(path):
        parts.append(open(path, encoding="utf-8").read() + "\n")
if os.path.exists("docs/partD_notes.md"):
    parts.append("## 10. My interpretation\n\n" + open("docs/partD_notes.md", encoding="utf-8").read() + "\n")
with open("reports/partD_support_assistant.md", "w", encoding="utf-8") as f:
    f.write("\n".join(parts))
print("wrote reports/partD_support_assistant.md")