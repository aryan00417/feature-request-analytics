"""
Run Phase 1 + 2 end to end:
raw CSV -> sentences -> rule-based labels -> data/processed/labeled_sentences.csv

Usage:
    python -m ml.label_data data/raw/sample_reviews.csv
"""
import sys
import pandas as pd
from ml.config import PROCESSED_DIR
from ml.preprocess import reviews_to_sentences
from ml.rules import label_sentence


def main(path: str):
    df = pd.read_csv(path)
    sents = reviews_to_sentences(df)
    sents["label"] = sents["sentence"].apply(label_sentence)
    out = PROCESSED_DIR / "labeled_sentences.csv"
    sents.to_csv(out, index=False)
    print(f"{len(df)} reviews -> {len(sents)} sentences")
    print(sents["label"].value_counts())
    print(f"Saved to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/sample_reviews.csv")
