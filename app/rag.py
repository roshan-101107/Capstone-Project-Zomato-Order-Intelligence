import json
import os
import re

from app.llm import chat, llm_available
from src.retrieval import _load_ce, dense_search, indexed_strings, load_docs, retrieve

REFUSAL = "I don't have information about that. Please contact support."
PROMPT_PATH = "prompts/rag_answer.txt"
DEFAULT_PROMPT = (
    "You are a policy assistant for a food-delivery app.\n"
    "Answer only using the context below. If the answer is not in the context, say you do not know.\n"
    "Reply in one or two short, friendly sentences in plain English. Do not repeat the question "
    "and do not add anything that is not in the context.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)
ALIASES = [
    (r"delivery (partner|boy|guy)|courier", "rider"),
    (r"not (picking up|answering)|unreachable|no response", "cannot be reached"),
    (r"compensat\w*|reimburs\w*", "refund"),
    (r"never received|did not receive|didn't receive|not received", "missing item"),
    (r"cooking|being prepared", "preparation started"),
]


def expand_query(q):
    extra = [canon for pat, canon in ALIASES if re.search(pat, q.lower())]
    return q + (" " + " ".join(extra) if extra else "")


def _read(path, key, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)[key]
    except Exception:
        return default


def load_prompt():
    if not os.path.exists(PROMPT_PATH):
        os.makedirs("prompts", exist_ok=True)
        with open(PROMPT_PATH, "w", encoding="utf-8") as f:
            f.write(DEFAULT_PROMPT)
    with open(PROMPT_PATH, encoding="utf-8") as f:
        return f.read()


def clean_answer(text):
    text = re.split(r"\n\s*\n", (text or "").strip())[0]
    text = re.sub(r"\s+", " ", text).strip().strip('"').strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(sentences[:2]).strip()

def _faithful(out, policy):
    """Accept a generated answer only if it adds no numbers, keeps every policy number and reuses the policy's words."""
    nums = lambda t: {n.replace(",", "") for n in re.findall(r"\d[\d,]*", t)}
    words = lambda t: {w for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 3}
    if nums(out) - nums(policy) or not nums(policy) <= nums(out):
        return False
    return len(words(out) & words(policy)) / max(1, len(words(out))) >= 0.5


def answer(question, threshold=None, method=None):
    threshold = threshold if threshold is not None else _read("experiments/guard_threshold.json", "threshold", 0.25)
    method = method or _read("experiments/best_retriever.json", "method", "hybrid")
    refusal = {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": None}
    try:
        top_sim = dense_search(question, 1)[0][1]
    except Exception:
        return refusal                                    # no index available: refuse safely
    refusal["top_similarity"] = round(float(top_sim), 4)
    if top_sim < threshold:                               # guard 1: dense similarity
        return refusal

    docs = load_docs()
    texts = {d["doc_id"]: d["text"] for d in docs}
    indexed = dict(zip(texts.keys(), indexed_strings(docs)))
    doc_id = retrieve(expand_query(question), method, 3)[0][0]

    cutoff = _read("experiments/ce_threshold.json", "cutoff", None)
    if cutoff is not None:                                # guard 2: cross-encoder relevance
        ce = _load_ce()
        if ce is not None and float(ce.predict([(question, indexed[doc_id])])[0]) < cutoff:
            return refusal

    out = ""
    if llm_available():
        prompt = load_prompt().replace("{context}", indexed[doc_id]).replace("{question}", question)
        out = clean_answer(chat(prompt, max_new_tokens=80))
        if out.lower().startswith("i do not know") or out.lower().startswith("i don't know"):
            return refusal 
        if out and not _faithful(out, texts[doc_id]):
            out = ""                                      # unfaithful wording: fall back to the policy text
                                       # guard 3: the model itself says it is not covered
    if not out:
        out = texts[doc_id]                               # stand-in: the retrieved policy text itself
    return {"answer": out, "refused": False, "sources": [doc_id], "top_similarity": refusal["top_similarity"]}