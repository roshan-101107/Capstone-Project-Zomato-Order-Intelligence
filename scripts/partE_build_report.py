import os

parts = ["# Part E: serving, MLOps and responsible AI\n"]
for path in ["reports/partE_a_latency.md", "reports/partE_b_drift.md", "reports/partE_c_responsible.md"]:
    if os.path.exists(path):
        parts.append(open(path, encoding="utf-8").read() + "\n")
if os.path.exists("docs/partE_notes.md"):
    parts.append("## My interpretation\n\n" + open("docs/partE_notes.md", encoding="utf-8").read() + "\n")
open("reports/partE_serving_and_responsible_ai.md", "w", encoding="utf-8").write("\n".join(parts))
print("wrote reports/partE_serving_and_responsible_ai.md")