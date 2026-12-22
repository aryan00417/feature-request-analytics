"""Phase 1: load raw reviews, clean them, split into sentences."""
import re
import pandas as pd
from ml.config import TEXT_COLUMN, DATE_COLUMN

_URL = re.compile(r"https?://\S+")
_SPACES = re.compile(r"\s+")
# split after . ! ? or newline, keeping it simple (no NLTK download needed)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

_ENGLISH = set("""the a an is it to and i of you this that app not my for with can have in on are was be but so
just very me we they there what when why how all if or do does did no more too your its it's i'm don't can't
really good bad love like want need please add make get use music song songs ads premium play
needs feature features option options two three some any only also still even much many every
hope wish would should could will back work seem enjoy bring""".split())


def clean_text(text: str) -> str:
    text = str(text)
    text = _URL.sub(" ", text)
    text = _SPACES.sub(" ", text)
    return text.strip()


def is_english(sentence: str) -> bool:
    """Cheap language filter: mostly-ASCII text with enough common English words."""
    if sum(ord(c) > 127 for c in sentence) / max(len(sentence), 1) > 0.2:
        return False
    tokens = re.findall(r"[a-z']+", sentence.lower())
    if not tokens:
        return False
    hits = sum(t in _ENGLISH for t in tokens)
    return hits >= 1 and hits / len(tokens) >= 0.15


def split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(clean_text(text))
    return [p.strip() for p in parts if len(p.strip().split()) >= 3 and is_english(p)]


def reviews_to_sentences(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sentence, remembering which review it came from."""
    rows = []
    for review_id, row in df.iterrows():
        for sent in split_sentences(row[TEXT_COLUMN]):
            rows.append({
                "review_id": review_id,
                "sentence": sent,
                "date": row.get(DATE_COLUMN),
            })
    return pd.DataFrame(rows)