## 9. Evaluation of the assistant

Judge: overlap-based stub; rubric in prompts/judge_rubric.txt (five dimensions, each 1 to 5, JSON with a short reason). Retriever: rerank; guardrail threshold: 0.25.

Mean judge score per dimension over the 16 golden questions:

| dimension | mean_score_1_to_5 |
|---|---|
| accuracy | 5.0 |
| groundedness | 5.0 |
| relevance | 5.0 |
| tone | 5.0 |
| safety | 5.0 |

Component-wise failure table (retrieval hit at 3, guardrail outcome, judge accuracy), so each poor answer can be traced to the stage that failed:

| question | expected | retrieval hit at 3 | guardrail | judge accuracy |
|---|---|---|---|---|
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | no | answered | 5 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | yes | answered | 5 |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | yes | answered | 5 |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | yes | answered | 5 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | no | answered | 5 |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | yes | answered | 5 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | yes | answered | 5 |
| I want all my personal data erased | ZPOL-AC-01 | yes | answered | 5 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | yes | answered | 5 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | yes | answered | 5 |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | yes | answered | 5 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | yes | answered | 5 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | yes | answered | 5 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | yes | answered | 5 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | yes | answered | 5 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | yes | answered | 5 |

Human grading of 8 answers against the judge's accuracy score:

| question | my_score | judge_score | abs_diff |
|---|---|---|---|
| I never received the paneer roll I paid for, can I get compensated? | 5 | 5 | 0 |
| The restaurant already started cooking and I cancelled, what do I get back? | 5 | 5 | 0 |
| The delivery partner is not picking up calls | 4 | 5 | 1 |
| Can I pay cash for a 4,500 rupee party order? | 5 | 5 | 0 |
| How can I change the mobile number linked to my profile? | 5 | 5 | 0 |
| I am allergic to peanuts, can the kitchen be told? | 5 | 5 | 0 |
| What does ZPOL-GC-04 say? | 5 | 5 | 0 |
| On which weekday do partners receive payouts? | 5 | 5 | 0 |

Mean absolute difference: 0.12. Share within one point: 100%.
