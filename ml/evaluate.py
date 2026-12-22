"""
Score the RULES against your hand-labeled gold set.

    python -m ml.evaluate

Your eval set over-samples rule-positives (120 of 300), so every metric is
re-weighted back to the size of the full dataset. That gives an honest
estimate of precision AND recall on all ~65k sentences.
"""
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, classification_report
from ml.config import PROCESSED_DIR

LABELS = ["feature_request", "bug_report", "complaint", "praise", "other"]


def load_gold() -> pd.DataFrame:
    """Merge your labels with the rules' guesses and add population weights."""
    sheet = pd.read_csv(PROCESSED_DIR / "eval_to_label.csv", encoding="utf-8-sig")
    rules = pd.read_csv(PROCESSED_DIR / "eval_rule_labels.csv")
    df = sheet.merge(rules, on="row_id")
    df["gold"] = df["gold"].astype(str).str.strip().str.lower()
    bad = ~df["gold"].isin(LABELS)
    if bad.any():
        print(f"WARNING: dropping {bad.sum()} rows with an empty/invalid gold label")
        df = df[~bad].copy()

    # weight each row by how many real sentences it stands for
    pop = pd.read_csv(PROCESSED_DIR / "labeled_sentences.csv")
    pop_pos = int((pop["label"] == "feature_request").sum())
    pop_neg = len(pop) - pop_pos
    is_pos = df["rule_label"] == "feature_request"
    df["weight"] = is_pos.map({True: pop_pos / is_pos.sum(), False: pop_neg / (~is_pos).sum()})
    return df.reset_index(drop=True)


def binary_report(y_true, y_pred, weights) -> dict:
    t = [y == "feature_request" for y in y_true]
    p = [y == "feature_request" for y in y_pred]
    prec, rec, f1, _ = precision_recall_fscore_support(
        t, p, sample_weight=weights, average="binary", zero_division=0)
    return {"precision": prec, "recall": rec, "f1": f1}


def show(name: str, m: dict):
    print(f"{name:<30}{m['precision']:>10.2f}{m['recall']:>10.2f}{m['f1']:>10.2f}")


def main():
    df = load_gold()
    n_gold = int((df.gold == "feature_request").sum())
    print(f"{len(df)} labeled rows | feature requests in your labels: {n_gold}\n")

    print(f"{'FEATURE_REQUEST detection':<30}{'precision':>10}{'recall':>10}{'F1':>10}")
    show("Rules (v4)", binary_report(df.gold, df.rule_label, df.weight))

    print("\n=== 5-class report for the rules (weighted) ===")
    print(classification_report(df.gold, df.rule_label, labels=LABELS,
                                sample_weight=df.weight, zero_division=0))

    fp = df[(df.rule_label == "feature_request") & (df.gold != "feature_request")]
    fn = df[(df.rule_label != "feature_request") & (df.gold == "feature_request")]
    print(f"False positives (rules said request, you said no): {len(fp)}")
    for _, r in fp.head(15).iterrows():
        print(f"  [{r.gold}] {r.sentence[:140]}")
    print(f"\nMissed requests (you said request, rules said no): {len(fn)}")
    for _, r in fn.head(15).iterrows():
        print(f"  [{r.rule_label}] {r.sentence[:140]}")

    pd.concat([fp.assign(error="false_positive"), fn.assign(error="missed")]).to_csv(
        PROCESSED_DIR / "rule_errors.csv", index=False)
    print("\nAll errors saved to data/processed/rule_errors.csv")


if __name__ == "__main__":
    main()  