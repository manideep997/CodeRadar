"""Lexical retrieval, tokenization and ranking metrics."""
from __future__ import annotations
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer

def tokenize(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z]+|\d+", text.lower().replace("_", " "))

def lexical(train: list[dict], candidates: list[dict], queries: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                          ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
    vec.fit([r[k] for r in train for k in ("query", "code")])
    return (vec.transform(queries) @ vec.transform([r["code"] for r in candidates]).T).toarray()

def hashed(texts: list[str], features: int):
    vec = HashingVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                          n_features=features, alternate_sign=False, norm="l2",
                          ngram_range=(1, 2), dtype=np.float32)
    return vec.transform(texts)

def rank_metrics(scores: np.ndarray, positive_ids: list[int], ks=(1, 5, 10)) -> dict:
    if scores.ndim != 2 or scores.shape[0] != len(positive_ids) or not positive_ids:
        raise ValueError("scores and nonempty positives must align")
    if any(i < 0 or i >= scores.shape[1] for i in positive_ids):
        raise ValueError("positive index out of range")
    # Stable tie handling: the candidate ordering is fixed and deterministic.
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.argmax(order == np.array(positive_ids)[:, None], axis=1) + 1
    return {"mrr": float(np.mean(1 / ranks)),
            **{f"recall@{k}": float(np.mean(ranks <= k)) for k in ks},
            "median_rank": float(np.median(ranks))}

def row_standardize(scores: np.ndarray) -> np.ndarray:
    return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(scores.std(axis=1, keepdims=True), 1e-6)
