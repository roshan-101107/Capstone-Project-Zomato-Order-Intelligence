import json

import pandas as pd

from app.llm import MODEL_NAME, llm_available
from app.rag import REFUSAL, answer, load_prompt
from src.report import md_table

load_prompt()                                   # makes sure prompts/rag_answer.txt exists
golden = json.load(open("data/golden_set.json"))
oos = json.load(open("data/oos_questions.json"))
backend = f"local model {MODEL_NAME}" if llm_available() else "stand-in (retrieved policy text returned verbatim)"
print("backend:", backend)

rows = []
for g in golden:
    r = answer(g["question"])
    rows.append({"question": g["question"], "expected": g["expected_doc_id"],
                 "used": ", ".join(r["sources"]) or "refused", "answer": r["answer"]})
    print("-", g["question"], "->", r["sources"], "|", r["answer"][:90])
gold = pd.DataFrame(rows)

orows = []
for q in oos:
    r = answer(q["question"])
    if r["refused"]:
        assert r["answer"] == REFUSAL, "refusal text differs from the required sentence"
    orows.append({"question": q["question"], "type": q["type"],
                  "top_similarity": r["top_similarity"], "refused": r["refused"]})
    print("OOS:", q["question"], "| refused:", r["refused"], "| similarity:", r["top_similarity"])
oos_table = pd.DataFrame(orows)

correct = int((gold["used"] == gold["expected"]).sum())
print("golden questions answered from the expected policy:", correct, "/ 16")
print("out-of-scope refused:", int(oos_table["refused"].sum()), "/ 8")

frag = ["## 5. Grounded answers and the similarity guardrail\n"]
frag.append(f"Backend: {backend}. Prompt: prompts/rag_answer.txt (retrieved context, the instruction 'Answer only using the context below. If the answer is not in the context, say you do not know', and the question). "
            "Refusal sentence (returned without generating when the top dense similarity is below the threshold): " + REFUSAL + "\n")
frag.append(f"Golden questions answered from the expected policy: {correct}/16.\n")
frag.append(md_table(gold) + "\n")
frag.append("Out-of-scope questions:\n")
frag.append(md_table(oos_table) + "\n")
with open("reports/partD_d_answers.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))
print("wrote reports/partD_d_answers.md")