"""
Train the sentence classifier on RULE labels, then test it on YOUR labels.

    python -m ml.train_classifier

Model A: plain TF-IDF + Logistic Regression (can only re-learn the rules).
Model B: same, but ALSO trained on copies of every request with the trigger
         phrases ("I wish", "please add"...) removed, so it must learn from
         context and can find requests the rules miss.
"""
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from ml.config import PROCESSED_DIR, MODELS_DIR
from ml.rules import FEATURE_PATTERNS
from ml.evaluate import load_gold, binary_report, show

_TRIGGERS = re.compile("|".join(f"(?:{p})" for p in FEATURE_PATTERNS))


def mask_triggers(text: str) -> str:
    return re.sub(r"\s+", " ", _TRIGGERS.sub(" ", text.lower())).strip()


def fit(X, y) -> Pipeline:
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=3)),
    ])
    return model.fit(X, y)


def main():
    gold = load_gold()
    data = pd.read_csv(PROCESSED_DIR / "labeled_sentences.csv")
    train = data[~data.index.isin(gold.row_id)]          # keep test sentences out of training
    X, y = train["sentence"].astype(str), train["label"]
    print(f"Training on {len(train)} sentences (test sentences excluded)")

    model_a = fit(X, y)

    pos = train[train["label"] == "feature_request"]
    masked = pos["sentence"].astype(str).map(mask_triggers)
    masked = masked[masked.str.split().str.len() >= 2]
    X_b = pd.concat([X, masked])
    y_b = pd.concat([y, pd.Series("feature_request", index=masked.index)])
    model_b = fit(X_b, y_b)

    pred_a = model_a.predict(gold["sentence"].astype(str))
    pred_b = model_b.predict(gold["sentence"].astype(str))

    print(f"\n{'FEATURE_REQUEST detection':<30}{'precision':>10}{'recall':>10}{'F1':>10}")
    show("Rules (v4)", binary_report(gold.gold, gold.rule_label, gold.weight))
    show("Model A (plain)", binary_report(gold.gold, pred_a, gold.weight))
    show("Model B (trigger-masked)", binary_report(gold.gold, pred_b, gold.weight))

    missed = (gold.gold == "feature_request") & (gold.rule_label != "feature_request")
    print(f"\nTrue requests the RULES missed in your set: {int(missed.sum())}")
    print(f"  Model A found: {int((pred_a[missed] == 'feature_request').sum())}")
    print(f"  Model B found: {int((pred_b[missed] == 'feature_request').sum())}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model_b, MODELS_DIR / "classifier.joblib")
    print("\nSaved Model B to models/classifier.joblib")


if __name__ == "__main__":
    main()