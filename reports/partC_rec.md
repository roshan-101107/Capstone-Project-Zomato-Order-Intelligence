## 6. Item-based collaborative filtering

Matrix: 3000 users x 80 restaurants, 19694 ratings, sparsity 0.9179. 20 percent of the ratings (seed 42) were held out; similarities and user means were fitted on the other 80 percent.

Neighbour rule: the restaurants the user rated in training that have positive similarity to the target restaurant; the (at most) 10 with the highest similarity are kept (ties broken by smaller restaurant_id); prediction = user mean + sum(similarity x centred rating) / sum(|similarity|). With no positive neighbour the user's mean is used; with no training rating at all, the global training mean.

| predictor | test_rmse |
|---|---|
| global mean | 1.1826 |
| item-based | 0.9853 |

Top-5 restaurants not already rated by the user, after refitting on all ratings:

| user_id | rank | restaurant_id | predicted_rating |
|---|---|---|---|
| 1.0 | 1.0 | 71.0 | 2.469076 |
| 1.0 | 2.0 | 58.0 | 2.343936 |
| 1.0 | 3.0 | 56.0 | 2.288605 |
| 1.0 | 4.0 | 46.0 | 2.282392 |
| 1.0 | 5.0 | 6.0 | 2.278685 |
| 2.0 | 1.0 | 42.0 | 4.781524 |
| 2.0 | 2.0 | 68.0 | 4.723649 |
| 2.0 | 3.0 | 10.0 | 4.698831 |
| 2.0 | 4.0 | 8.0 | 4.680101 |
| 2.0 | 5.0 | 59.0 | 4.644614 |
| 3.0 | 1.0 | 1.0 | 4.0 |
| 3.0 | 2.0 | 11.0 | 4.0 |
| 3.0 | 3.0 | 12.0 | 4.0 |
| 3.0 | 4.0 | 13.0 | 4.0 |
| 3.0 | 5.0 | 14.0 | 4.0 |
