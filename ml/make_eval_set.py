"""
Create a hand-labeling file (your TEST SET).

    python -m ml.make_eval_set

Creates two files in data/processed/:
  eval_to_label.csv  -> row_id, sentence, gold   (YOU fill the 'gold' column)
  eval_rule_labels.csv -> row_id, rule_label     (hidden from you while labeling)

'gold' must be ONE of: feature_request / bug_report / complaint / praise / other
Definition of feature_request: the user asks for NEW or CHANGED functionality.
(Not: lower prices, fewer ads, bug fixes, nostalgia.)
"""
import sys
import pandas as pd
from ml.config import PROCESSED_DIR

n_pos = int(sys.argv[1]) if len(sys.argv) > 1 else 120
n_neg = int(sys.argv[2]) if len(sys.argv) > 2 else 180

df = pd.read_csv(PROCESSED_DIR / "labeled_sentences.csv")
pos = df[df.label == "feature_request"].sample(min(n_pos, (df.label == "feature_request").sum()), random_state=42)
neg = df[df.label != "feature_request"].sample(n_neg, random_state=42)
sample = pd.concat([pos, neg]).sample(frac=1, random_state=1)  # shuffle

sheet = pd.DataFrame({"row_id": sample.index, "sentence": sample["sentence"].values, "gold": ""})
rules = pd.DataFrame({"row_id": sample.index, "rule_label": sample["label"].values})

sheet.to_csv(PROCESSED_DIR / "eval_to_label.csv", index=False)
rules.to_csv(PROCESSED_DIR / "eval_rule_labels.csv", index=False)
print(f"Wrote {len(sheet)} rows ({len(pos)} rule-positive + {len(neg)} others)")