import os

REQUIRED = {
    "Part A": ["data/generate_data.py", "data/orders.csv", "data/train.csv", "data/test.csv",
               "data/train_imputed.csv", "data/test_imputed.csv", "src/cleaning.py", "src/analysis.py",
               "scripts/partA_clean_and_audit.py", "scripts/partA_eda_tests_report.py",
               "reports/partA_data_audit.md"],
    "Part B": ["src/features.py", "src/modeling.py", "src/cls_modeling.py", "scripts/partB_eta_linear.py",
               "scripts/partB_eta_trees.py", "scripts/partB_eta_final.py", "scripts/partB_cancel_models.py",
               "scripts/partB_cancel_final.py", "scripts/partB_neural.py", "experiments/experiment_log.csv",
               "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib", "models/cancel_threshold.json",
               "models/cancel_mlp.pt", "reports/partB_eta_model.md", "reports/partB_cancel_risk.md",
               "reports/partB_neural_challenger.md"],
    "Part C": ["scripts/partC_segments.py", "scripts/partC_anomalies.py", "scripts/partC_recommender.py",
               "reports/partC_customer_intelligence.md"],
    "Part D": ["prompts/triage_zero_shot.txt", "prompts/triage_few_shot.txt", "prompts/rag_answer.txt",
               "prompts/judge_rubric.txt", "data/oos_questions.json", "app/llm.py", "app/triage.py",
               "app/rag.py", "app/judge.py", "guardrails/input_guard.py", "guardrails/output_guard.py",
               "scripts/partD_triage.py", "scripts/partD_build_index.py", "scripts/partD_retrieval.py",
               "scripts/partD_answers.py", "scripts/partD_guards.py", "scripts/partD_guard2.py",
               "scripts/partD_eval.py", "reports/partD_support_assistant.md"],
    "Part E": ["app/main.py", "mlops/monitoring.py", "tests/api_checks.py", "scripts/partE_latency.py"],
}
NOTES = ["docs/partA_my_notes.md", "docs/partB_eta_notes.md", "docs/partB_cancel_notes.md",
         "docs/partB_neural_notes.md", "docs/partC_notes.md", "docs/partD_notes.md"]
INIT = ["src/__init__.py", "app/__init__.py", "guardrails/__init__.py", "mlops/__init__.py", "tests/__init__.py"]

problems = 0
for part, files in REQUIRED.items():
    missing = [f for f in files if not os.path.exists(f)]
    problems += len(missing)
    print(f"{part}: {len(files) - len(missing)}/{len(files)} present" + (f" | MISSING: {missing}" if missing else ""))
for f in INIT:
    if not os.path.exists(f):
        problems += 1
        print("MISSING package file:", f)
for f in NOTES:
    if not os.path.exists(f):
        problems += 1
        print("MISSING notes file:", f)
    elif os.path.getsize(f) < 300:
        problems += 1
        print("EMPTY or too short notes file:", f)
print("everything present" if problems == 0 else f"{problems} problem(s) found")