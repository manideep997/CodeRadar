"""Two-tower neural retrieval, with NumPy forward/backward passes and Adam."""
from __future__ import annotations
import numpy as np

class DualEncoder:
    def __init__(self, features=4096, hidden=128, embedding=64, seed=42):
        self.features, self.hidden, self.embedding = features, hidden, embedding
        rng = np.random.default_rng(seed)
        a = rng.normal(0, np.sqrt(2 / (features + hidden)), (features, hidden)).astype(np.float32)
        b = rng.normal(0, np.sqrt(2 / (hidden + embedding)), (hidden, embedding)).astype(np.float32)
        self.params = {"q1": a.copy(), "q2": b.copy(), "c1": a.copy(), "c2": b.copy()}
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step = 0

    def forward(self, x, tower):
        h = np.tanh(x @ self.params[tower + "1"])
        z = h @ self.params[tower + "2"]
        norm = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
        return z / norm, (x, h, norm)

    def backward(self, e, cache, de, tower):
        x, h, norm = cache
        dz = (de - e * np.sum(de * e, axis=1, keepdims=True)) / norm
        dh = (dz @ self.params[tower + "2"].T) * (1 - h * h)
        return {tower + "1": np.asarray(x.T @ dh), tower + "2": h.T @ dz}

    def train_batch(self, q, c, lr=0.002, temperature=0.08):
        qe, qc = self.forward(q, "q")
        ce, cc = self.forward(c, "c")
        logits = qe @ ce.T / temperature
        n = len(qe)
        target = np.arange(n)
        def softmax(a):
            ex = np.exp(a - a.max(axis=1, keepdims=True))
            return ex / ex.sum(axis=1, keepdims=True)
        p, p_trans = softmax(logits), softmax(logits.T)
        loss = -0.5 * (np.log(p[target, target] + 1e-12).mean() +
                       np.log(p_trans[target, target] + 1e-12).mean())
        p[target, target] -= 1
        p_trans[target, target] -= 1
        dl = (p + p_trans.T) / (2 * n * temperature)
        grads = {**self.backward(qe, qc, dl @ ce, "q"),
                 **self.backward(ce, cc, dl.T @ qe, "c")}
        self.step += 1
        for k, g in grads.items():
            self.m[k] = .9 * self.m[k] + .1 * g
            self.v[k] = .999 * self.v[k] + .001 * g * g
            self.params[k] -= lr * (self.m[k] / (1 - .9 ** self.step)) / (np.sqrt(self.v[k] / (1 - .999 ** self.step)) + 1e-8)
        return float(loss)

    def encode(self, x, tower, batch_size=256):
        return np.concatenate([self.forward(x[i:i+batch_size], tower)[0]
                               for i in range(0, x.shape[0], batch_size)], axis=0)

    def save(self, path):
        np.savez_compressed(path, dimensions=[self.features, self.hidden, self.embedding], **self.params)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            obj = cls(*map(int, f["dimensions"]))
            for k in obj.params:
                obj.params[k] = f[k].copy()
        return obj
