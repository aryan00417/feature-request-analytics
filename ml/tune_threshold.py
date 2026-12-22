"""
Pick the probability cut-off for the embedding model, using your labels.

    python -m ml.tune_threshold

The model was trained on a test set where ~28% of sentences are requests, but in the
full data far fewer are. So its 0.5 cut-off is too generous. We scan cut-offs,
re-weighted to the full dataset, and save the best one to models/threshold.json.
"""
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
from ml.config import MODELS_DIR, PROCESSED_DIR
from ml.evaluate import load_gold, binary_report
from ml.train_embedding import make_clf, load_round2


def main():
    gold = load_gold()
    emb = np.load(PROCESSED_DIR / "embeddings.npy")
    X = emb[gold["row_id"].values]
    y = (gold["gold"] == "feature_request").values
    r2 = load_round2()
    if r2 is not None:
        X2 = emb[r2["row_id"].values]
        y2 = (r2["gold"] == "feature_request").values

    proba = np.zeros(len(gold))
    seeds = [0, 1, 2]
    for seed in seeds:                       # repeat CV 3 times and average, to reduce noise
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            Xtr, ytr = X[tr], y[tr]
            if r2 is not None:
                Xtr, ytr = np.vstack([Xtr, X2]), np.concatenate([ytr, y2])
            proba[te] += make_clf().fit(Xtr, ytr).predict_proba(X[te])[:, 1] / len(seeds)

    print(f"{'cut-off':>8}{'precision':>11}{'recall':>9}{'F1':>7}{'~requests found in all data':>30}")
    best = (0, 0.5)
    for t in np.arange(0.30, 0.96, 0.05):
        pred = proba >= t
        m = binary_report(gold["gold"], np.where(pred, "feature_request", "other"), gold["weight"])
        found = int(gold.loc[pred, "weight"].sum())
        print(f"{t:>8.2f}{m['precision']:>11.2f}{m['recall']:>9.2f}{m['f1']:>7.2f}{found:>30,}")
        if m["f1"] > best[0]:
            best = (m["f1"], float(round(t, 2)))

    MODELS_DIR.mkdir(exist_ok=True)
    (MODELS_DIR / "threshold.json").write_text(json.dumps({"threshold": best[1]}))
    print(f"\nBest F1 {best[0]:.2f} at cut-off {best[1]} -> saved to models/threshold.json")


if __name__ == "__main__":
    main()