## 2. Retrieval index

Each document is indexed as the string '<doc_id>: <text>'. Embedder: sentence-transformers all-MiniLM-L6-v2; dimension 384; all vectors are unit length (asserted within 1e-6). Stored in a persisted ChromaDB collection created with cosine distance (similarity = 1 - distance), with metadata category = the two letters after ZPOL-.

Longest policy text: 130 characters. Longest indexed string '<doc_id>: <text>': 142 characters. A recursive character splitter with chunk size 300 leaves all 18 documents as single chunks in both cases, so one document is one chunk. Splitting these short, self-contained policies would only cut a rule from its conditions and damage the answer.

Collection count: 18.

Metadata-filtered query (only refund policies, category = RF): 'How do I get my money back for a cancelled order?'

| doc_id | similarity (1 - distance) | indexed string |
|---|---|---|
| ZPOL-RF-02 | 0.603 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| ZPOL-RF-03 | 0.5399 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
| ZPOL-RF-01 | 0.4447 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
