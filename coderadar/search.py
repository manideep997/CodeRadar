"""In-memory retrieval index with scores calculated over a fixed candidate set."""
from __future__ import annotations
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .retrieval import tokenize, hashed, row_standardize
from .neural import DualEncoder

class SearchIndex:
    def __init__(self, rows, model: DualEncoder, neural_weight: float):
        if not rows:
            raise ValueError("empty index")
        self.rows, self.model, self.weight = rows, model, neural_weight
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None,
            lowercase=False, ngram_range=(1,2), sublinear_tf=True, dtype=np.float32)
        self.vectorizer.fit([r[k] for r in rows if r["split"] == "train" for k in ("query","code")])
        codes = [r["code"] for r in rows]
        self.lexical_codes = self.vectorizer.transform(codes)
        self.neural_codes = model.encode(hashed(codes, model.features),"c")

    def search(self, query: str, k=5, mode="hybrid") -> list[dict]:
        if not query.strip() or not 1 <= k <= 50 or mode not in {"lexical","neural","hybrid"}:
            raise ValueError("invalid query, k or mode")
        lex = (self.vectorizer.transform([query]) @ self.lexical_codes.T).toarray()
        neu = self.model.encode(hashed([query], self.model.features),"q") @ self.neural_codes.T
        scores = {"lexical":lex, "neural":neu, "hybrid":(1-self.weight)*row_standardize(lex)+self.weight*row_standardize(neu)}[mode][0]
        order = np.argsort(-scores, kind="stable")[:k]
        return [{**self.rows[i], "score":float(scores[i]), "lexical_score":float(lex[0,i]), "neural_score":float(neu[0,i])} for i in order]
