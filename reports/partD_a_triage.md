## 1. Ticket triage (100 tickets drawn with tickets.sample(100, random_state=42))

Backend: deterministic keyword stub. Greedy decoding (do_sample=False). Unparsable or invalid outputs count as errors.

Few-shot examples (text-disjoint from the evaluation sample, asserted in the script):

| ticket text | label |
|---|---|
| delivery time keeps increasing urgent | delivery_delay |
| I want my money back | refund |
| you sent the wrong order please help | wrong_item |
| money was deducted but order failed very disappointed | payment_failure |
| biryani tasted bad and smelled off urgent | food_quality |
| cannot log in to my account urgent | account |

### zero-shot: accuracy 1.00, invalid-output rate 0.00

| label | precision | recall | support |
|---|---|---|---|
| delivery_delay | 1.0 | 1.0 | 18 |
| refund | 1.0 | 1.0 | 13 |
| wrong_item | 1.0 | 1.0 | 18 |
| payment_failure | 1.0 | 1.0 | 23 |
| food_quality | 1.0 | 1.0 | 15 |
| account | 1.0 | 1.0 | 13 |

Confusion matrix (rows = true label, columns = predicted label; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

### few-shot: accuracy 1.00, invalid-output rate 0.00

| label | precision | recall | support |
|---|---|---|---|
| delivery_delay | 1.0 | 1.0 | 18 |
| refund | 1.0 | 1.0 | 13 |
| wrong_item | 1.0 | 1.0 | 18 |
| payment_failure | 1.0 | 1.0 | 23 |
| food_quality | 1.0 | 1.0 | 15 |
| account | 1.0 | 1.0 | 13 |

Confusion matrix (rows = true label, columns = predicted label; invalid outputs are not in the matrix):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |
