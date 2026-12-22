"""
Phase 3: find every feature request in ALL sentences, then group them into themes.

    python -m ml.extract_themes          # default 15 themes
    python -m ml.extract_themes 20       # choose how many themes

Outputs (in data/processed/):
  requests.csv  one row per detected request: sentence, date, probability, theme
  themes.csv    one row per theme: name, size, example sentences
"""
import json
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from ml.config import PROCESSED_DIR, MODELS_DIR

# words that appear in nearly every request and say nothing about the TOPIC
GENERIC = {"spotify", "app", "music", "song", "songs", "please", "pls", "plz", "wish", "add", "like", "just",
           "want", "need", "needs", "way", "option", "feature", "features", "bring", "back", "make", "able",
           "use", "really", "even", "get", "know", "hope", "love", "would", "great", "nice", "better", "good",
           "think", "let", "give", "new", "time", "lot", "stop", "fix", "thing", "things", "people", "premium",
           "don", "doesn", "didn", "isn", "aren", "won", "ve", "ll", "listen", "listening", "annoying"}


def main(n_themes: int = 15):
    data = pd.read_csv(PROCESSED_DIR / "labeled_sentences.csv")
    emb = np.load(PROCESSED_DIR / "embeddings.npy")
    clf = joblib.load(MODELS_DIR / "embedding_clf.joblib")
    thr_file = MODELS_DIR / "threshold.json"
    thr = json.loads(thr_file.read_text())["threshold"] if thr_file.exists() else 0.5

    data["p_request"] = clf.predict_proba(emb)[:, 1]
    mask = (data["p_request"] >= thr).values
    req = data[mask].copy()
    E = emb[mask]
    print(f"Cut-off {thr}: {len(req)} of {len(data)} sentences detected as feature requests")

    k = max(2, min(n_themes, len(req) // 20))
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(E)
    req["theme_id"] = km.labels_

    tfidf = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | GENERIC), ngram_range=(1, 2),
                            min_df=3, max_df=0.3)
    T = tfidf.fit_transform(req["sentence"].astype(str))
    terms = np.array(tfidf.get_feature_names_out())

    rows = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        top = np.asarray(T[idx].mean(axis=0)).ravel().argsort()[::-1][:3]
        name = ", ".join(terms[top])
        centroid = E[idx].mean(axis=0)
        closest = idx[np.argsort(-(E[idx] @ centroid))[:3]]
        examples = " || ".join(req["sentence"].iloc[closest].str.slice(0, 120))
        rows.append({"theme_id": c, "theme": name, "count": len(idx),
                     "share": round(len(idx) / len(req), 3), "examples": examples})
    themes = pd.DataFrame(rows).sort_values("count", ascending=False)
    req["theme"] = req["theme_id"].map(dict(zip(themes["theme_id"], themes["theme"])))

    req.reset_index().rename(columns={"index": "row_id"})[
        ["row_id", "sentence", "date", "p_request", "theme_id", "theme"]].to_csv(
        PROCESSED_DIR / "requests.csv", index=False, encoding="utf-8-sig")
    themes.to_csv(PROCESSED_DIR / "themes.csv", index=False, encoding="utf-8-sig")

    print("\nTOP THEMES")
    for _, r in themes.iterrows():
        print(f"\n[{r['count']:>5}] {r['theme']}")
        for ex in r["examples"].split(" || "):
            print(f"        - {ex}")
    print("\nSaved data/processed/requests.csv and themes.csv")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 15)