"""Scores NEW feedback text with the trained model (loaded lazily on first use)."""
from collections import Counter
import joblib
import numpy as np
from ml.config import PROCESSED_DIR, MODELS_DIR
from ml.preprocess import split_sentences

NEW_THEME_SIM = 0.40   # a request less similar than this to every known theme is "new / unlisted"


class Analyzer:
    def __init__(self, store):
        self.store = store
        self._encoder = None

    def _load(self):
        if self._encoder is not None:
            return
        from sentence_transformers import SentenceTransformer
        self._encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self._encoder.max_seq_length = 128
        self._clf = joblib.load(MODELS_DIR / "embedding_clf.joblib")

        # one centroid per theme, from the already-detected requests
        emb = np.load(PROCESSED_DIR / "embeddings.npy", mmap_mode="r")
        req = self.store.requests
        E = np.asarray(emb[req["row_id"].values])
        ids, cents = [], []
        for tid, grp in req.groupby("theme_id"):
            c = E[grp.index.values].mean(axis=0)
            cents.append(c / (np.linalg.norm(c) + 1e-9))
            ids.append(int(tid))
        self._ids = ids
        self._cents = np.vstack(cents)
        self._names = dict(zip(self.store.themes["theme_id"].astype(int), self.store.themes["theme"]))

    def analyze_sentences(self, sentences: list[str]) -> list[dict]:
        self._load()
        E = self._encoder.encode(sentences, batch_size=64, normalize_embeddings=True)
        p = self._clf.predict_proba(E)[:, 1]
        sims = E @ self._cents.T
        best = sims.argmax(axis=1)
        out = []
        for i, s in enumerate(sentences):
            is_req = bool(p[i] >= self.store.threshold)
            tid = self._ids[int(best[i])]
            sim = float(sims[i, best[i]])
            out.append({
                "sentence": s, "p_request": round(float(p[i]), 3), "is_request": is_req,
                "theme_id": tid if is_req else None,
                "theme": self._names.get(tid) if is_req else None,
                "similarity": round(sim, 3),
                "new_theme": bool(is_req and sim < NEW_THEME_SIM),
            })
        return out

    def analyze(self, text: str) -> list[dict]:
        sentences = split_sentences(text)
        return self.analyze_sentences(sentences) if sentences else []

    def analyze_bulk(self, texts: list[str]) -> dict:
        flat, owners = [], []
        for i, t in enumerate(texts):
            for s in split_sentences(t):
                flat.append(s)
                owners.append(i + 1)                      # 1-based review number
        if not flat:
            return {"reviews": len(texts), "sentences": 0, "requests": 0, "themes": [], "items": []}

        results = self.analyze_sentences(flat)
        for r, owner in zip(results, owners):
            r["review"] = owner
        reqs = sorted((r for r in results if r["is_request"]), key=lambda r: -r["p_request"])
        counts = Counter("New / unlisted request" if r["new_theme"] else r["theme"] for r in reqs)
        return {
            "reviews": len(texts), "sentences": len(flat), "requests": len(reqs),
            "themes": [{"theme": k, "count": v} for k, v in counts.most_common()],
            "items": reqs,
        }