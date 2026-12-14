# Zomato Order Intelligence Platform

A capstone project that builds one end-to-end system on synthetic food-delivery data: an audited order dataset, a delivery-time (ETA) model, a cancellation-risk classifier with a neural-network challenger, customer segmentation, anomaly detection and a restaurant recommender, a retrieval-based support assistant with guardrails, and a served, monitored, fairness-checked API. All data is synthetic and produced by `data/generate_data.py` (seed 2026). No real Zomato data is used.

## Free-path choices

- **Environment:** Python 3.12.10 on Windows. Libraries are pinned in `requirements.txt` (CPU build of PyTorch).
- **Language model:** the deterministic stub (`USE_STUB=1`) is used for ticket triage, answers and the judge, because the laptop could not run 200 generations with Qwen 2.5 0.5B in a reasonable time. Triage uses keyword rules, answers return the retrieved policy text verbatim, and the judge is an overlap-based scorer. This is a documented free fallback, not a generative model, and it ignores the prompts, so the zero-shot and few-shot prompts give identical results.
- **Embeddings:** all-MiniLM-L6-v2 (384 dimensions), run locally.
- **Re-ranker:** cross-encoder/ms-marco-MiniLM-L-6-v2.
- **Vector store:** ChromaDB, in-process, cosine distance, in `chroma_store/` (git-ignored; rebuilt by `scripts/partD_build_index.py`).
- **Docker:** Docker was not installed on the development laptop, so the image build was not executed. The Dockerfile is committed and is graded by reading it. The API was started locally with Uvicorn and its `/health` endpoint answered; the endpoints are checked with FastAPI's test client (see `docs/verification_log.md`).

## Setup and reproduction (run from the repository root)

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # on Mac or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set the import path and the stub switch once per terminal. PowerShell: `$env:PYTHONPATH="."` and `$env:USE_STUB="1"`. Mac or Linux: prefix each command with `PYTHONPATH=. USE_STUB=1`.

**One command runs everything in order and writes `docs/verification_log.md`:** `python scripts/run_all.py` (add `--quick` to skip the four slow training scripts and reuse the saved models, or `--docker` to also build the image). The individual commands, in order:

| Step | Command | Prints (key result) |
|---|---|---|
| Data | `python data/generate_data.py` | 12400 rows, 12000 unique order ids, 400 duplicates |
| A: clean, split, impute | `python scripts/partA_clean_and_audit.py` | cleaned row count 11960; train 9568, test 2392 |
| A: EDA and tests | `python scripts/partA_eda_tests_report.py` | wrote sections 6 to 9 into the report |
| B1: baseline and rank check | python scripts/partB_eta.py | baseline RMSE 14.75, rank 31 equals 31 columns |.
| B1: linear models | `python scripts/partB_eta_linear.py` | linear regression CV RMSE 5.416; Lasso, Ridge, ElasticNet and kNN tables |
| B1: tree models | `python scripts/partB_eta_trees.py` | experiment log now has 13 runs |
| B1: final ETA model | `python scripts/partB_eta_final.py` | FINAL test RMSE 5.584, 62.1 percent better than baseline |
| B2: cancellation models | `python scripts/partB_cancel_models.py` | best by CV PR-AUC: XGBoost (near-tie with logistic regression) |
| B2: threshold and SHAP | `python scripts/partB_cancel_final.py` | chosen threshold 0.58; SHAP additivity passed |
| B3: neural network | `python scripts/partB_neural.py` | parameter counts equal; checkpoint reload passed; comparison table |
| C: segments | `python scripts/partC_segments.py` | K = 3 chosen; PCA ratios sum to 1 |
| C: anomalies | `python scripts/partC_anomalies.py` | z-score rule F1 1.0; isolation forest 0.975 |
| C: recommender | `python scripts/partC_recommender.py` | RMSE 0.9853 item-based against 1.1826 global mean |
| D: triage | `python scripts/partD_triage.py` | accuracy 1.00 for both prompts (stub) |
| D: index | `python scripts/partD_build_index.py` | collection count 18; vectors unit length |
| D: retrievers | `python scripts/partD_retrieval.py` | best retriever: re-ranked; chosen threshold 0.25 |
| D: second guard | `python scripts/partD_guard2.py` | cross-encoder guard compared with dense-only; adopted: False |
| D: answers | `python scripts/partD_answers.py` | 16 of 16 golden questions answered from the expected policy; 4 of 8 out-of-scope refused |
| D: guards | `python scripts/partD_guards.py` | precision and recall per level; harmful-content and output-guard tables |
| D: evaluation | `python scripts/partD_eval.py` | judge means; human against judge: mean absolute difference 0.12 |
| E: API checks | `python tests/api_checks.py` | ALL API CHECKS PASSED |
| E: latency | `python scripts/partE_latency.py` | P50, P95 and P99 over 200 requests |
| E: release gates | `python mlops/pipeline_gates.py` | ALL GATES PASSED (exit 0); with `--break-column distance_km` it fails (exit 1) |
| E: drift | `python mlops/drift.py` | no PSI above 0.2 unshifted; distance_km and weather above 0.2 shifted |
| E: responsible AI | `python scripts/partE_responsible.py` | fairness table, privacy table, oversight bands |
| E: Part E report | `python scripts/partE_build_report.py` | wrote the Part E report |

## How to run the API
## User interfaces (optional, not part of the graded API)
- Before using the support chat in either app, build the search index once with `python scripts/partD_build_index.py` (it needs internet the first time to download the small embedding models); without it the chat answers every question with the refusal sentence.

Both apps run only on your own machine, load the saved models and data directly, and upload nothing. No screenshots or images are stored in the repository.

```
python -m pip install -r requirements-ui.txt
streamlit run app/dashboard.py
streamlit run app/user_app.py --server.port 8501
```

- **`app/dashboard.py` (results dashboard):** one page with tabs for the headline metrics, the test orders ranked by cancellation risk with an explanation for each order, a form to predict a new order, customer segments, flagged anomalies, restaurant recommendations, the support chat and every generated report.
- **`app/user_app.py` (user workspace):** a seven-page workspace with a dark sidebar. *Delivery time* and *Cancellation risk* take an order, show the estimate or risk band with the reasons behind it, and offer "what changes if" scenario comparisons (heavy rain, dinner rush, late night, promotion, long distance, large order). *AI Support* is a chat with clickable FAQ questions. *Customer intelligence* shows the segments and restaurant recommendations. *System & settings* lists the model status and up to 50 predictions from the current session, with a JSON export. *Help & tutorial* has the full FAQ.
- The support replies in `user_app.py` come from hand-written templates in `app/replies.py`, chosen by the policy the retriever finds, so they sound natural and cannot add facts. They are not generated by a language model. The graded `/support/ask` endpoint still returns the retrieved policy text.

1. Set the two variables above, then `uvicorn app.main:app --port 8000`.
2. Open the `/docs` page of the server on your own machine to try the six endpoints (`/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`).
3. Docker (not executed on the development laptop, see the Docker note above): `docker build -t zomato-api .` then `docker run -p 8000:8000 zomato-api`. The expected behaviour is that `/health`, `/info` and the two prediction endpoints work, while `/support/ask` returns the refusal sentence with `refused: true`, because the git-ignored Chroma store is not in the image; run `python scripts/partD_build_index.py` and copy `chroma_store/` in to enable it.
4. Optional dashboard: `python -m pip install -r requirements-ui.txt`, then `streamlit run app/dashboard.py`.

- The user workspace app is a convenience layer and was tested by hand only; the graded evidence is in `docs/verification_log.md`.

## Layout

- `data/`: the unchanged generator, the generated files, the train and test splits, `oos_questions.json`
- `src/`: reusable cleaning, features, modelling, retrieval, recommender and report helpers
- `scripts/`: one reproducible entry point per stage (plus `run_all.py`)
- `models/`: fitted pipelines, the threshold and the neural checkpoint (each under 25 MB)
- `reports/`: the seven generated Part reports
- `experiments/`: the experiment log and sweep results
- `prompts/`: triage, answer and judge prompts
- `app/`: the graded FastAPI service (`main.py`), the assistant modules (`llm.py`, `triage.py`, `rag.py`, `judge.py`), `replies.py` (hand-written FAQ and reply templates) and two optional Streamlit apps, `dashboard.py` and `user_app.py`
- `guardrails/`: input and output guards; `mlops/`: release gates, monitoring and drift detection
- `tests/`: executable API assertions
- `docs/`: model cards, decision records, notes and the verification log

## Data dictionary: orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | Identifier of the order |
| customer_id | Joins to customers.csv |
| restaurant_id | Joins to restaurants.csv |
| order_ts | Order time, stored as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | City, with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | Number of items |
| order_value_inr | Basket value in Indian Rupees; some rows are stored as text such as INR 1,240 |
| distance_km | Restaurant-to-customer distance |
| prep_time_min | Kitchen preparation time |
| rider_load | Orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, card, cod or wallet |
| promo_used | 0 or 1 |
| delivery_time_min | Target of Part B, Stage 1 (ETA) |
| cancelled | 0 or 1; target of Part B, Stage 2 (cancellation risk) |
| refund_issued | 0 or 1; recorded after the order outcome |

## Other data files

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments, used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5). A separate rating panel; user_id is not the customer_id of customers.csv.
- `tickets.csv`: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- `help_center.json`: 18 policy documents (doc_id, text).
- `golden_set.json`: 16 questions, each with the expected_doc_id that answers it.
- `anomaly_truth.csv`: order_id of the 120 orders with an injected abnormal basket; used only to score anomaly detectors in Part C.
- `oos_questions.json`: 8 out-of-scope questions written for the guardrail sweep (Part D).

## Verification caveats

- The language model is a stub, so the triage score of 1.00, the identical zero-shot and few-shot results and the 5.0 judge scores say little about a real model. Human grading and the judge agree closely (mean absolute difference 0.12) mainly because the stub returns the policy text itself.
- An alias list in the answer step (for example, "delivery partner" means "rider") was written after seeing retrieval failures on the golden questions, so the 16 of 16 result is optimistic. The unaliased retrieval figures are in the retriever comparison.
- All four near-domain out-of-scope questions (London, Gold membership, scheduling, tipping) are answered with the closest policy instead of refused, because their similarity overlaps with real questions. A second guard with a cross-encoder was tried and rejected, because it refused real customer questions.
- Cancellation risk is only moderately predictable (test PR-AUC 0.348). The fairness selection ratio across cities is 0.7612, below 0.80, but each city has only 25 to 41 cancellations.
- The ETA model is unreliable when distance is missing (RMSE 14.17 on 91 test orders), so the API requires `distance_km`.
- The data is synthetic, so none of these figures describes real Zomato performance.