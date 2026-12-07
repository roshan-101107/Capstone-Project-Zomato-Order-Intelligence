import json
import re

import numpy as np

EMB_NAME = "all-MiniLM-L6-v2"
CE_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_emb = {"kind": None, "model": None}
_ce = {"tried": False, "model": None}
_bm = {"bm25": None}


def load_docs(path="data/help_center.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def indexed_strings(docs):
    return [f"{d['doc_id']}: {d['text']}" for d in docs]


def category(doc_id):
    return doc_id.split("-")[1]          # ZPOL-RF-01 -> RF


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _init():
    if _emb["kind"] is not None:
        return
    strings = indexed_strings(load_docs())
    try:
        from sentence_transformers import SentenceTransformer

        _emb["model"] = SentenceTransformer(EMB_NAME)
        _emb["kind"] = f"sentence-transformers {EMB_NAME}"
    except Exception as exc:
        print("Embedding model unavailable, using the TF-IDF stand-in:", repr(exc)[:120])
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+")
        vec.fit(strings)
        _emb["model"] = vec
        _emb["kind"] = "TF-IDF stand-in"


def embedder_name():
    _init()
    return _emb["kind"]


def embed(texts):
    _init()
    if _emb["kind"].startswith("sentence"):
        return np.asarray(_emb["model"].encode(list(texts), normalize_embeddings=True), dtype=float)
    return _emb["model"].transform(list(texts)).toarray()


def get_collection(reset=False):
    import chromadb

    client = chromadb.PersistentClient(path="chroma_store")
    if reset:
        try:
            client.delete_collection("help_center")
        except Exception:
            pass
    try:
        return client.get_or_create_collection("help_center", configuration={"hnsw": {"space": "cosine"}})
    except Exception:
        return client.get_or_create_collection("help_center", metadata={"hnsw:space": "cosine"})


# ---------- (a) dense ----------
def dense_search(query, k=10):
    res = get_collection().query(query_embeddings=embed([query]).tolist(), n_results=k)
    return [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


# ---------- (b) BM25 ----------
def _bm25():
    if _bm["bm25"] is None:
        from rank_bm25 import BM25Okapi

        docs = load_docs()
        _bm["ids"] = [d["doc_id"] for d in docs]
        _bm["bm25"] = BM25Okapi([tokenize(s) for s in indexed_strings(docs)])
    return _bm


def bm25_search(query, k=10):
    b = _bm25()
    scores = b["bm25"].get_scores(tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], b["ids"][i]))
    return [(b["ids"][i], float(scores[i])) for i in order if scores[i] > 0][:k]


# ---------- (c) hybrid: reciprocal rank fusion ----------
def hybrid_search(query, k=10, rrf_k=60):
    dense = dense_search(query, 10)
    bm25 = bm25_search(query, 10)
    score = {}
    for rank, (doc, _) in enumerate(dense, start=1):
        score[doc] = score.get(doc, 0) + 1 / (rrf_k + rank)
    for rank, (doc, _) in enumerate(bm25, start=1):
        score[doc] = score.get(doc, 0) + 1 / (rrf_k + rank)
    dense_rank = {doc: r for r, (doc, _) in enumerate(dense, start=1)}
    order = sorted(score, key=lambda d: (-score[d], dense_rank.get(d, 99), d))
    return [(d, score[d]) for d in order[:k]]


# ---------- (d) hybrid top 10 re-ordered by a cross-encoder ----------
def _load_ce():
    if not _ce["tried"]:
        _ce["tried"] = True
        try:
            from sentence_transformers import CrossEncoder

            _ce["model"] = CrossEncoder(CE_NAME)
        except Exception as exc:
            print("Cross-encoder unavailable; row (d) will equal row (c):", repr(exc)[:120])
    return _ce["model"]


def reranker_name():
    return CE_NAME if _load_ce() is not None else "none (row d equals row c)"


def rerank_search(query, k=10):
    cands = hybrid_search(query, 10)
    ce = _load_ce()
    if ce is None:
        return cands[:k]
    text = dict(zip([d["doc_id"] for d in load_docs()], indexed_strings(load_docs())))
    scores = ce.predict([(query, text[d]) for d, _ in cands])
    order = sorted(range(len(cands)), key=lambda i: (-scores[i], cands[i][0]))
    return [(cands[i][0], float(scores[i])) for i in order][:k]


def retrieve(query, method="hybrid", k=10):
    return {"dense": dense_search, "bm25": bm25_search,
            "hybrid": hybrid_search, "rerank": rerank_search}[method](query, k)