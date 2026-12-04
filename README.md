# Zomato Order Intelligence Platform

A capstone project that builds one end-to-end system on synthetic food-delivery data: a cleaned and audited order dataset, a delivery-time model, a cancellation-risk model with a neural-network challenger, customer segmentation and anomaly detection, a support assistant, and a served, monitored API. All data is synthetic and produced by `data/generate_data.py` (seed 2026).

Python version used: 3.12.10.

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

## How to reproduce (run from the repository root)

Set the path first (PowerShell): `$env:PYTHONPATH="."`

| Step | Command | What it prints |
|---|---|---|
| Generate data | `python data/generate_data.py` | 12400 rows, 400 duplicates, cancel rate 0.0653 |
| Part A: clean, split, impute, report sections 1 to 5 | `python scripts/partA_clean_and_audit.py` | cleaned row count 11960, split 9568 / 2392 |
| Part A: EDA, tests, report sections 6 to 9 | `python scripts/partA_eda_tests_report.py` | wrote sections 6 to 9 into the report |

More steps will be added as each Part is built.