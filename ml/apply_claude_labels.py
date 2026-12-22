"""
Fill the 'gold' column of eval_to_label.csv by MATCHING SENTENCE TEXT (not row order),
so a miscounted list can never shift labels onto the wrong sentences.

1. Create data/processed/claude_labels.txt and paste the label lines into it.
   Each line looks like:   first words of the sentence|label
2. Run:  python -m ml.apply_claude_labels
"""
import re
import shutil
import pandas as pd
from ml.config import PROCESSED_DIR
from ml.evaluate import LABELS


def key(text) -> str:
    """Lowercase letters+digits only, so quotes/punctuation/emojis can't break matching."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


sheet_path = PROCESSED_DIR / "eval_to_label.csv"
backup = PROCESSED_DIR / "eval_to_label_before_claude.csv"
if not backup.exists():
    shutil.copy(sheet_path, backup)

rules = []
with open(PROCESSED_DIR / "claude_labels.txt", encoding="utf-8-sig", errors="ignore") as f:
    for line in f:
        if "|" not in line:
            continue
        prefix, label = line.rstrip("\n").rsplit("|", 1)
        label = label.strip().lower()
        if label not in LABELS:
            print("Skipping bad line:", line.strip())
            continue
        if key(prefix):
            rules.append((key(prefix), label, prefix.strip()))

sheet = pd.read_csv(sheet_path, encoding="utf-8-sig")
used = set()
gold = []
for sent in sheet["sentence"]:
    k = key(sent)
    hits = [(len(p), lab, i) for i, (p, lab, _) in enumerate(rules) if k.startswith(p)]
    if hits:
        _, lab, i = max(hits)       # longest matching prefix wins
        used.add(i)
        gold.append(lab)
    else:
        gold.append("")
sheet["gold"] = gold
sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")

print(f"Labeled {sum(g != '' for g in gold)} of {len(sheet)} rows")
print(sheet["gold"].replace("", "(unlabeled)").value_counts().to_string())
for s in sheet.loc[sheet["gold"] == "", "sentence"]:
    print("  UNLABELED ROW:", str(s)[:90])
for i, (_, _, raw) in enumerate(rules):
    if i not in used:
        print("  LABEL LINE MATCHED NOTHING:", raw)