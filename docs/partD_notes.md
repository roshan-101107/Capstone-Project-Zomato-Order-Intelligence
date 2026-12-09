### Triage and Few-Shot Changes

Both prompts achieved 100% accuracy with zero invalid outputs and identical confusion matrices because the system used a keyword-based stand-in instead of a real language model. Therefore, few-shot examples had no effect on classification. With a real LLM, examples could improve JSON formatting, label selection and handling of ambiguous complaints. However, 100% accuracy does not prove quality because the dataset contains only 30 base complaint phrases and the rules were designed around them.

### Index and Chunking

The longest policy is 130 characters, while the longest indexed string is 142 characters. Since the chunk size is 300, every policy fits into a single chunk. Splitting these short, self-contained policies could separate important conditions and reduce context. Document IDs are included because customers may search directly using policy codes such as ZPOL-GC-04.

### Comparing the Four Retrievers

The re-ranked retriever was selected because it achieved the highest MRR of 0.862 while maintaining a Hit Rate@3 of 0.875. Hybrid retrieval also achieved a Hit Rate@3 of 0.875 but ranked relevant documents less consistently. BM25 had the weakest MRR at 0.6224, showing that keyword-only search struggles when customers use wording different from the original policies.

### Failure Analysis 1: Delivery Partner Not Picking Up Calls

The expected policy was ZPOL-DL-02, but none of the retrievers placed it within the top three. This is a vocabulary mismatch: the policy uses "rider cannot be reached", while the customer says "delivery partner is not picking up calls". A query-rewriting mechanism or an alias dictionary mapping "delivery partner" to "rider" could improve retrieval.

### Failure Analysis 2: ZPOL-GC-04

BM25 successfully ranked ZPOL-GC-04 first, while dense retrieval placed it at rank 10. This is an exact identifier-matching problem. Embeddings are designed to understand semantic meaning rather than reliably match arbitrary policy codes. Hybrid retrieval also improved the result by combining semantic and keyword-based search.

### Similarity Threshold

A threshold of 0.25 was selected because it achieved the highest combined rate of 0.833, with all 16 in-scope questions answered and four out-of-scope questions correctly refused. A threshold that is too low allows unrelated questions to receive potentially incorrect answers, while a threshold that is too high rejects valid questions. Since the similarity ranges of in-scope and out-of-scope questions overlap, no single threshold can separate them perfectly.

### Input Guard

The keyword-based guard can produce false positives when harmless messages contain words such as "system" or "ignore". It can also miss attacks that express malicious instructions using different wording. The second-level classifier helps identify such rephrased attempts. However, even a perfect combined score on 20 test prompts does not prove robustness because the detection rules were developed alongside the test cases.

### Harmful-Content Policy and Output Guard

The system handles sensitive content differently depending on its nature. Self-harm messages receive a supportive response rather than an automatic block, while violent, hateful and harassing content is blocked. Angry but non-abusive customers are still allowed to receive professional assistance. The output guard additionally protects privacy by masking email addresses, phone numbers and card-like numbers while removing links outside the approved domain list.

### Evaluation and Cascading Failures

The evaluation uses a deterministic overlap-based judge because the machine could not run the language model. This can produce high groundedness scores because the stand-in returns retrieved policy text directly, resulting in strong word overlap with the expected answers. However, good retrieval does not guarantee a correct response. An early retrieval or threshold failure can affect answer generation and consequently reduce the judge's accuracy score.

### Human Grading Versus the Judge

The overlap-based judge and human evaluation may disagree because matching words does not necessarily mean understanding the actual policy. A response can contain many relevant terms while missing an important condition or giving an incomplete explanation. Human evaluation considers meaning and correctness, whereas the stand-in mainly measures textual similarity.

### Limitations

The system uses a deterministic stand-in instead of a real language model, so its results do not fully represent real-world LLM performance. The evaluation is limited to 16 golden questions, and the similarity threshold cannot perfectly distinguish near-domain questions from valid policy queries. Additionally, the retrieval system has a vocabulary gap for terms such as "delivery partner", which could be improved through query rewriting and alias mapping.