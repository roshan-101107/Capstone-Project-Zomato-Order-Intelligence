import numpy as np
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.report import md_table
from src.retrieval import category, embed, embedder_name, get_collection, indexed_strings, load_docs

docs = load_docs()
strings = indexed_strings(docs)
assert len(docs) == 18

# ---------- lengths and chunking ----------
max_text = max(len(d["text"]) for d in docs)
max_idx = max(len(s) for s in strings)
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
assert all(len(splitter.split_text(d["text"])) == 1 for d in docs)
assert all(len(splitter.split_text(s)) == 1 for s in strings)
print("longest policy text:", max_text, "chars | longest indexed string:", max_idx, "chars")
print("recursive splitter with chunk size 300: all 18 documents stay single chunks (text alone and indexed string)")

# ---------- embeddings ----------
vecs = embed(strings)
dim = vecs.shape[1]
norms = np.linalg.norm(vecs, axis=1)
assert np.all(np.abs(norms - 1) < 1e-6), "a vector is not unit length"
if embedder_name().startswith("sentence"):
    assert dim == 384, "unexpected embedding dimension"
print("embedder:", embedder_name(), "| dimension:", dim, "| all 18 vectors have unit length (within 1e-6)")

# ---------- persisted Chroma collection (cosine distance) ----------
col = get_collection(reset=True)
col.add(
    ids=[d["doc_id"] for d in docs],
    embeddings=vecs.tolist(),
    documents=strings,
    metadatas=[{"category": category(d["doc_id"])} for d in docs],
)
count = col.count()
print("collection count:", count)

# ---------- metadata-filtered query: refund policies only ----------
query = "How do I get my money back for a cancelled order?"
res = col.query(query_embeddings=embed([query]).tolist(), n_results=3, where={"category": "RF"})
rows = []
for i, d, doc in zip(res["ids"][0], res["distances"][0], res["documents"][0]):
    rows.append({"doc_id": i, "similarity (1 - distance)": round(1 - d, 4), "indexed string": doc})
filtered = pd.DataFrame(rows)
print(filtered[["doc_id", "similarity (1 - distance)"]].to_string(index=False))

frag = ["## 2. Retrieval index\n"]
frag.append(f"Each document is indexed as the string '<doc_id>: <text>'. Embedder: {embedder_name()}; dimension {dim}; all vectors are unit length (asserted within 1e-6). "
            "Stored in a persisted ChromaDB collection created with cosine distance (similarity = 1 - distance), with metadata category = the two letters after ZPOL-.\n")
frag.append(f"Longest policy text: {max_text} characters. Longest indexed string '<doc_id>: <text>': {max_idx} characters. "
            "A recursive character splitter with chunk size 300 leaves all 18 documents as single chunks in both cases, so one document is one chunk. "
            "Splitting these short, self-contained policies would only cut a rule from its conditions and damage the answer.\n")
frag.append(f"Collection count: {count}.\n")
frag.append(f"Metadata-filtered query (only refund policies, category = RF): '{query}'\n")
frag.append(md_table(filtered) + "\n")
with open("reports/partD_b_index.md", "w", encoding="utf-8") as f:
    f.write("\n".join(frag))
print("wrote reports/partD_b_index.md")