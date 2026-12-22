"""
Download real Google Play reviews for any app (no API key needed).

Usage:
    python -m ml.scrape_reviews com.spotify.music 5000
    python -m ml.scrape_reviews com.whatsapp 3000

Find an app's id in its Play Store URL: ...details?id=<this part>
"""
import sys
import pandas as pd
from google_play_scraper import reviews, Sort
from ml.config import RAW_DIR


def scrape(app_id: str, count: int = 3000) -> pd.DataFrame:
    result, _ = reviews(app_id, lang="en", country="us", sort=Sort.MOST_RELEVANT, count=count)
    df = pd.DataFrame(result)[["content", "score", "at"]]
    df["app"] = app_id
    return df


if __name__ == "__main__":
    app_id = sys.argv[1] if len(sys.argv) > 1 else "com.spotify.music"
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    df = scrape(app_id, count)
    out = RAW_DIR / f"{app_id}.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} reviews to {out}")
