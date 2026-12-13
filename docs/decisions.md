# Decision Records

## Decision 1: Exclude prep_time_min from the ETA features
- **Context:** `prep_time_min` is the actual kitchen preparation time of this particular order, which is only known after the food has been cooked, not when the estimate is shown to the customer.
- **Decision:** Exclude `prep_time_min` from the ETA model so that predictions use only information available at order time. The restaurant's usual preparation time (`avg_prep_min`) is used instead.
- **Consequence:** Excluding it may reduce predictive accuracy somewhat (I did not measure by how much), but it prevents data leakage and makes the reported test RMSE of 5.584 minutes an honest estimate of real deployment performance.

## Decision 2: Serve XGBoost instead of the neural network
- **Context:** XGBoost achieved a higher test PR-AUC of 0.348 compared to 0.259 for the neural network. It also had a lower operational cost of INR 5,349 versus INR 5,631 per 1,000 orders.
- **Decision:** Select XGBoost as the production cancellation-risk model because it provides better predictive performance and lower business cost.
- **Consequence:** SHAP can be used to explain individual predictions, while PyTorch is not required in the API deployment, reducing infrastructure complexity.

## Decision 3: Use the keyword stand-in for ticket triage
- **Context:** The laptop could not complete the 200 text-generation runs needed for the triage evaluation with Qwen in a reasonable time.
- **Decision:** Use the deterministic keyword-based stand-in allowed by the brief to complete the triage evaluation, and document the limitation clearly.
- **Consequence:** Zero-shot and few-shot prompts produced identical results with 100% accuracy. This reflects how the stand-in works, because its rules were written for the 30 base complaint phrases in this data and it ignores the prompt, so it is not evidence of genuine language-model performance.

## Decision 4: Require distance_km in the API
- **Context:** Orders with missing distance produced an RMSE of 14.17 minutes across 91 test orders, which is almost as poor as the baseline of 14.75.
- **Decision:** Make `distance_km` a mandatory input for ETA predictions instead of imputing a median value at serving time.
- **Consequence:** Requests without a distance are rejected with a validation error (422) instead of receiving an unreliable estimate. The model itself does not become more accurate, but the weakest segment is no longer served.

# Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Data drift in distance or weather | Medium | High | Monitor PSI with the drift script. A PSI of 0.1 to 0.2 means monitor, and above 0.2 triggers investigation and retraining. |
| Too few cancellations per city to judge fairness | High | Medium | Report per-city metrics with their counts, avoid conclusions from small samples, and re-check on larger data. |
| Prompt injection against the chatbot | Medium | High | Two-level input guard, a similarity threshold plus a relevance check before answering, and an output guard that masks personal data and removes unlisted links. |
| Personal data in support tickets | Medium | High | Mask personal data in outputs, store no identifiers in prediction logs, and restrict access to ticket text. |
| Weak language model (stand-in) | High | High | Document the limitation, and replace the keyword stand-in with a properly evaluated language model when enough computing resources are available. |