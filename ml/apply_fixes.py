"""
Apply your corrected labels from rule_errors.csv back into eval_to_label.csv.

    python -m ml.apply_fixes

Edit ONLY the 'gold' column in data/processed/rule_errors.csv, save as CSV, then run this.
A backup of your original labels is kept in eval_to_label_original.csv.
"""
import shutil
import pandas as pd
from ml.config import PROCESSED_DIR
from ml.evaluate import LABELS

sheet_path = PROCESSED_DIR / "eval_to_label.csv"
backup = PROCESSED_DIR / "eval_to_label_original.csv"
if not backup.exists():
    shutil.copy(sheet_path, backup)

sheet = pd.read_csv(sheet_path, encoding="utf-8-sig")
errs = pd.read_csv(PROCESSED_DIR / "rule_errors.csv", encoding="utf-8-sig")
errs["gold"] = errs["gold"].astype(str).str.strip().str.lower()
bad = errs[~errs["gold"].isin(LABELS)]
if len(bad):
    raise SystemExit(f"{len(bad)} rows in rule_errors.csv have an invalid gold label. Fix them and re-run.")

fixes = dict(zip(errs["row_id"], errs["gold"]))
old = sheet["gold"].astype(str).str.strip().str.lower()
sheet["gold"] = [fixes.get(rid, g) for rid, g in zip(sheet["row_id"], old)]
changed = int((sheet["gold"] != old).sum())
sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")
print(f"Updated {changed} labels in eval_to_label.csv")