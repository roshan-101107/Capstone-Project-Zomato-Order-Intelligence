import os


def section(path, start, end=None, limit=3500):
    if not os.path.exists(path):
        print(f"[missing file] {path}\n")
        return
    text = open(path, encoding="utf-8").read()
    i = text.find(start)
    if i < 0:
        print(f"[marker not found] {start!r} in {path}\n")
        return
    j = text.find(end, i + len(start)) if end else -1
    print(text[i: j if j > 0 else len(text)][:limit].strip() + "\n")


print("=== LATENCY ===")
section("reports/partE_a_latency.md", "| P50", "20 sample log lines", 700)
print("=== DRIFT ===")
section("reports/partE_b_drift.md", "### (a)", None, 5000)
print("=== FAIRNESS ===")
section("reports/partE_c_responsible.md", "### (i)", "### (ii)", 2500)
print("=== OVERSIGHT ===")
section("reports/partE_c_responsible.md", "### (iv)", None, 2500)
print("=== INPUT GUARD SCORES, FALSE POSITIVES AND MISSES ===")
section("reports/partD_e_guards.md", "| check |", "## 7.", 2500)
print("=== HARMFUL CONTENT ===")
section("reports/partD_e_guards.md", "## 7.", "## 8.", 2500)
print("=== OUTPUT GUARD ===")
section("reports/partD_e_guards.md", "## 8.", None, 3000)
print("=== ANSWERS AND GUARDRAILS ===")
section("reports/partD_d_answers.md", "Golden questions answered", "| question", 300)
section("reports/partD_d_answers.md", "Out-of-scope questions:", None, 1800)
print("=== SECOND GUARD ===")
section("reports/partD_d2_guard2.md", "## 5b", None, 2500)
print("=== EVALUATION ===")
section("reports/partD_f_eval.md", "Mean judge score", None, 4000)
print("=== GATES, FAILING RUN ===")
section("docs/verification_log.md", "## release gates (deliberately failing run)", "## drift", 1800)