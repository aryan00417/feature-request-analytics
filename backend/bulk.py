"""Reads an uploaded CSV of feedback and finds the column that holds the text."""
import io
import pandas as pd

PREFERRED = ["content", "review", "reviews", "text", "feedback", "comment", "comments",
             "body", "message", "description", "response", "answer"]
MAX_ROWS = 2000     # keep demos fast: ~2,000 reviews take about a minute on a laptop CPU


def read_feedback_csv(csv_text: str, column: str | None = None):
    """Returns (texts, column_used, all_columns, truncated)."""
    csv_text = csv_text.lstrip("\ufeff")
    try:
        df = pd.read_csv(io.StringIO(csv_text), on_bad_lines="skip")
    except Exception as e:
        raise ValueError(f"Could not read this file as CSV: {e}")
    if df.empty or len(df.columns) == 0:
        raise ValueError("The CSV has no rows.")

    cols = [str(c) for c in df.columns]
    df.columns = cols

    if column and column in cols:
        use = column
    else:
        lower = {c.lower().strip(): c for c in cols}
        use = next((lower[n] for n in PREFERRED if n in lower), None)
        if use is None:
            candidates = [c for c in cols
                          if not pd.api.types.is_numeric_dtype(df[c])
                          and not pd.api.types.is_datetime64_any_dtype(df[c])]
            if not candidates:
                raise ValueError("Could not find a text column in this CSV.")
            use = max(candidates, key=lambda c: df[c].dropna().astype(str).str.len().mean())

    texts = [t for t in df[use].dropna().astype(str).tolist() if t.strip()]
    truncated = len(texts) > MAX_ROWS
    return texts[:MAX_ROWS], use, cols, truncated