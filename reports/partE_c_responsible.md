## Responsible AI

### (i) Fairness by city (test set, at the chosen threshold 0.58)

| city | orders | positives | selection_rate | true_positive_rate | false_positive_rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1853 | 0.5758 | 0.1588 | 0.1979 |
| Delhi | 450 | 25 | 0.1667 | 0.6 | 0.1412 | 0.2 |
| Hyderabad | 426 | 29 | 0.1784 | 0.6552 | 0.1436 | 0.25 |
| Mumbai | 525 | 29 | 0.219 | 0.6897 | 0.1915 | 0.1739 |
| Pune | 473 | 41 | 0.1712 | 0.5122 | 0.1389 | 0.2593 |

Demographic parity difference (largest minus smallest selection rate): 0.0523. Equal-opportunity difference (largest minus smallest true-positive rate): 0.1775. Selection ratio (lowest divided by highest selection rate): 0.7612 (below 0.80, flagged).

### (ii) Privacy classification of every column and key of the generated data files

| file | column or key | classification | reason | decision |
|---|---|---|---|---|
| restaurants.csv | restaurant_id | non-identifying | identifies a business, not a person | keep |
| restaurants.csv | cuisine | non-identifying | business attribute | keep |
| restaurants.csv | rating | non-identifying | business attribute | keep |
| restaurants.csv | avg_prep_min | non-identifying | business attribute | keep |
| restaurants.csv | price_tier | non-identifying | business attribute | keep |
| customers.csv | customer_id | direct identifier | points to exactly one person | pseudonymise before sharing; never in logs |
| customers.csv | city | quasi-identifier | combined with behaviour it narrows a person down | keep; generalise if published |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile | keep for analysis only |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural profile | keep for analysis only |
| customers.csv | promo_share | quasi-identifier | behavioural profile | keep for analysis only |
| customers.csv | late_night_share | quasi-identifier | behavioural profile, can reveal habits | keep for analysis only |
| orders.csv | order_id | direct identifier | links to one person's order | pseudonymise before sharing; never in logs |
| orders.csv | customer_id | direct identifier | points to exactly one person | pseudonymise before sharing; never in logs |
| orders.csv | restaurant_id | quasi-identifier | with time and city it can single out an order | keep; do not log with other fields |
| orders.csv | order_ts | quasi-identifier | exact time plus place can single out an order | keep for analysis; not in logs |
| orders.csv | city | quasi-identifier | location proxy | keep |
| orders.csv | items | non-identifying | basket size | keep |
| orders.csv | order_value_inr | quasi-identifier | extreme baskets are unique | keep; not in logs |
| orders.csv | distance_km | quasi-identifier | proxy for the home location | keep; not in logs |
| orders.csv | prep_time_min | non-identifying | kitchen attribute | keep |
| orders.csv | rider_load | non-identifying | operational attribute | keep |
| orders.csv | weather | non-identifying | environment | keep |
| orders.csv | payment_mode | non-identifying | category with few values | keep |
| orders.csv | promo_used | non-identifying | binary flag | keep |
| orders.csv | delivery_time_min | non-identifying | outcome | keep |
| orders.csv | cancelled | non-identifying | outcome | keep |
| orders.csv | refund_issued | non-identifying | outcome | keep |
| anomaly_truth.csv | order_id | direct identifier | links to one person's order | use only for scoring detectors |
| interactions.csv | user_id | direct identifier | pseudonymous panel id, re-linkable to a taste profile | pseudonymise before sharing |
| interactions.csv | restaurant_id | non-identifying | identifies a business | keep |
| interactions.csv | rating | quasi-identifier | combined with user_id it reveals taste | keep with the id pseudonymised |
| tickets.csv | ticket_id | direct identifier | record id of a person's complaint | pseudonymise before sharing |
| tickets.csv | text | direct identifier | free text can hold names, phone numbers and addresses | mask personal data before storing or sharing |
| tickets.csv | category | non-identifying | label | keep |
| help_center.json | doc_id | non-identifying | policy identifier | keep |
| help_center.json | text | non-identifying | public policy text | keep |
| golden_set.json | question | non-identifying | test question written for this exercise | keep |
| golden_set.json | expected_doc_id | non-identifying | policy identifier | keep |

Pseudonymisation replaces identifiers with a token while a mapping that can re-identify the person still exists somewhere. Anonymisation removes identifiers irreversibly, so nobody can re-identify the person.

### (iv) Human oversight

Band edges come from the Stage 2 cost sweep: the upper edge is the cost-optimal threshold 0.58; the lower edge 0.44 is the lowest threshold whose training out-of-fold cost is within 10 percent of the minimum. A call costs INR 15 (from the brief); an automated message is assumed to cost INR 5 (an assumption, the brief gives no figure).

| band | action | orders_per_1000 | cancellations_per_1000_in_band | action_cost_per_1000_inr |
|---|---|---|---|---|
| low risk (p below 0.44) | no action | 689.8 | 18.4 | 0.0 |
| medium risk (0.44 to below 0.58) | proactive confirmation message (automated) | 125.0 | 7.9 | 625.0 |
| high risk (0.58 and above) | human support call | 185.2 | 39.3 | 2778.0 |
