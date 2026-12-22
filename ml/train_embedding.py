"""
Semantic classifier: sentence embeddings + Logistic Regression, trained on YOUR labels.

    python -m ml.train_embedding

- Scores it with 5-fold cross-validation on your 300 labeled sentences
  (each sentence is predicted by a model that never saw it).
- On the first run it also writes data/processed/to_label_round2.csv:
  150 sentences the model finds interesting. Label them (same 'gold' column),
  run this script again, and the model learns from them too.
  (Round-2 labels are used for TRAINING only, never for scoring.)
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from ml.config import PROCESSED_DIR, MODELS_DIR
from ml.evaluate import load_gold, binary_report, show, LABELS

ROUND2 = PROCESSED_DIR / "to_label_round2.csv"


def make_clf():
    return LogisticRegression(max_iter=2000, class_weight="balanced", C=2)


def load_round2():
    if not ROUND2.exists():
        return None
    r = pd.read_csv(ROUND2, encoding="utf-8-sig")
    r["gold"] = r["gold"].astype(str).str.strip().str.lower()
    r = r[r["gold"].isin(LABELS)]
    return r if len(r) else None


def main():
    gold = load_gold()
    data = pd.read_csv(PROCESSED_DIR / "labeled_sentences.csv")
    emb = np.load(PROCESSED_DIR / "embeddings.npy")

    X = emb[gold["row_id"].values]
    y = (gold["gold"] == "feature_request").values
    r2 = load_round2()
    if r2 is not None:
        X2 = emb[r2["row_id"].values]
        y2 = (r2["gold"] == "feature_request").values
        print(f"Using {len(r2)} round-2 labels for training ({int(y2.sum())} requests)")

    pred = np.zeros(len(gold), dtype=bool)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        Xtr, ytr = X[tr], y[tr]
        if r2 is not None:
            Xtr, ytr = np.vstack([Xtr, X2]), np.concatenate([ytr, y2])
        pred[te] = make_clf().fit(Xtr, ytr).predict(X[te])
    pred_lbl = np.where(pred, "feature_request", "other")

    print(f"\n{'FEATURE_REQUEST detection':<30}{'precision':>10}{'recall':>10}{'F1':>10}")
    show("Rules (v4)", binary_report(gold.gold, gold.rule_label, gold.weight))
    show("Embedding model (5-fold CV)", binary_report(gold.gold, pred_lbl, gold.weight))

    missed = ((gold["gold"] == "feature_request") & (gold["rule_label"] != "feature_request")).values
    print(f"\nTrue requests the RULES missed in your set: {int(missed.sum())}")
    print(f"  Embedding model found: {int(pred[missed].sum())}")

    # final model: train on everything labeled
    Xf, yf = X, y
    if r2 is not None:
        Xf, yf = np.vstack([X, X2]), np.concatenate([y, y2])
    clf = make_clf().fit(Xf, yf)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(clf, MODELS_DIR / "embedding_clf.joblib")
    print("\nSaved models/embedding_clf.joblib")

    if not ROUND2.exists():
        data["p_request"] = clf.predict_proba(emb)[:, 1]
        pool = data[(data["label"] != "feature_request") & (~data.index.isin(gold["row_id"]))]
        top = pool.nlargest(100, "p_request")
        rest = pool.drop(top.index)
        unsure = rest.iloc[(rest["p_request"] - 0.5).abs().argsort()[:50]]
        batch = pd.concat([top, unsure]).sample(frac=1, random_state=1)
        pd.DataFrame({"row_id": batch.index, "sentence": batch["sentence"].values,
                      "gold": ""}).to_csv(ROUND2, index=False, encoding="utf-8-sig")
        print(f"Wrote {len(batch)} sentences to label -> {ROUND2.name}")
    else:
        print("(to_label_round2.csv already exists, not overwritten)")


if __name__ == "__main__":
    main()