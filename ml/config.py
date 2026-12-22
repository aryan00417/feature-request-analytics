from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

# Column in your raw CSV that holds the review text
TEXT_COLUMN = "content"
# Optional date column (used later for the trend chart)
DATE_COLUMN = "at"
