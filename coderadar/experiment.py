"""Train on train only; choose checkpoints and hybrid weight on validation only."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
from .neural import DualEncoder
from .retrieval import hashed, lexical, rank_metrics, row_standardize

def run(rows, out: Path, epochs=12, seed=42, batch_size=64, features=4096, hidden=128, embedding=64):
    if epochs < 1 or batch_size < 2:
        raise ValueError("epochs must be positive and batch size >= 2")
    train, val, test = ([r for r in rows if r["split"] == s] for s in ("train", "validation", "test"))
    if not all((train, val, test)):
        raise ValueError("all splits must contain rows")
    out.mkdir(parents=True, exist_ok=True)
    model = DualEncoder(features, hidden, embedding, seed)
    rng = np.random.default_rng(seed)
    q = hashed([r["query"] for r in train], features)
    c = hashed([r["code"] for r in train], features)
    def matrices(part):
        return hashed([r["query"] for r in part], features), hashed([r["code"] for r in part], features)
    vq, vc = matrices(val)
    hist, best_score = [], -1
    start = time.monotonic()
    for epoch in range(epochs):
        indexes = rng.permutation(len(train))
        losses = []
        for i in range(0, len(indexes), batch_size):
            ix = indexes[i:i+batch_size]
            if len(ix) > 1:
                losses.append(model.train_batch(q[ix], c[ix]))
        scores = model.encode(vq, "q") @ model.encode(vc, "c").T
        metric = rank_metrics(scores, list(range(len(val))))
        hist.append({"epoch": epoch+1, "train_loss": float(np.mean(losses)), "validation_mrr": metric["mrr"]})
        print(f"epoch {epoch+1:02d} loss={hist[-1]['train_loss']:.4f} validation MRR={metric['mrr']:.4f}", flush=True)
        if metric["mrr"] > best_score:
            best_score = metric["mrr"]
            model.save(out / "model.npz")
    model = DualEncoder.load(out / "model.npz")
    def score(part):
        pq, pc = matrices(part)
        neural = model.encode(pq, "q") @ model.encode(pc, "c").T
        lex = lexical(train, part, [r["query"] for r in part])
        return neural, lex
    vn, vl = score(val)
    weights = [0, .25, .5, .75, 1]
    weight = max(weights, key=lambda w: rank_metrics(w*row_standardize(vn)+(1-w)*row_standardize(vl), list(range(len(val))))["mrr"])
    tn, tl = score(test)
    hybrid = weight * row_standardize(tn) + (1-weight)*row_standardize(tl)
    metrics = {
        "seed": seed, "epochs": epochs, "batch_size": batch_size, "features": features,
        "hidden": hidden, "embedding": embedding, "candidate_count": len(test),
        "train_count": len(train), "validation_count": len(val), "selected_epoch": max(hist,key=lambda e:e["validation_mrr"])["epoch"],
        "hybrid_neural_weight": weight, "training_seconds": round(time.monotonic()-start, 2),
        "test": {name: rank_metrics(scores, list(range(len(test)))) for name,scores in [("tfidf",tl),("neural",tn),("hybrid",hybrid)]},
        "history": hist}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    return metrics
