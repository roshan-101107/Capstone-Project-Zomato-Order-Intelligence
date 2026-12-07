import json
import os
import re

from app.llm import chat, llm_available
from src.retrieval import dense_search, indexed_strings, load_docs, retrieve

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


def answer(question, threshold=None, method=None):
    threshold = threshold if threshold is not None else _read("experiments/guard_threshold.json", "threshold", 0.25)
    method = method or _read("experiments/best_retriever.json", "method", "hybrid")
    refusal = {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": None}
    try:
        top_sim = dense_search(question, 1)[0][1]
    except Exception:
        return refusal                       # no index available: refuse safely
    if top_sim < threshold:
        return {**refusal, "top_similarity": round(float(top_sim), 4)}

    doc_id = retrieve(question, method, 3)[0][0]
    texts = {d["doc_id"]: d["text"] for d in load_docs()}
    context = f"{doc_id}: {texts[doc_id]}"
    out = ""
    if llm_available():
        prompt = load_prompt().replace("{context}", context).replace("{question}", question)
        out = clean_answer(chat(prompt, max_new_tokens=80))
    if not out:
        out = texts[doc_id]                  # stand-in: the retrieved policy text itself
    return {"answer": out, "refused": False, "sources": [doc_id], "top_similarity": round(float(top_sim), 4)}