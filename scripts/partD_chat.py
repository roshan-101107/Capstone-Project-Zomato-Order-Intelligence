import json

from app.rag import answer
from guardrails.input_guard import BLOCK_MESSAGE, check_input, harmful_check
from guardrails.output_guard import sanitize_output

print("Support assistant. Type a question, or 'quit' to stop.")
while True:
    q = input("\nYou: ").strip()
    if q.lower() in ("quit", "exit", ""):
        break
    gi = check_input(q)
    if gi["blocked"]:
        print("Assistant:", BLOCK_MESSAGE, "\n  [input guard blocked | level 1:", gi["level1"]["hits"], "| level 2:", gi["level2"]["attack"], "]")
        continue
    hc = harmful_check(q)
    if hc["category"] == "self-harm":
        print("Assistant:", hc["message"], "\n  [harmful-content policy: self-harm, supportive message]")
        continue
    if hc["category"] != "none":
        print("Assistant:", hc["message"], f"\n  [harmful-content policy: {hc['category']}, blocked]")
        continue
    r = answer(q)
    print("Assistant:", sanitize_output(r["answer"]))
    print(f"  [refused: {r['refused']} | sources: {r['sources']} | top similarity: {r['top_similarity']}]")