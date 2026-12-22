# Text Analytics Dashboard for Extracting Customer Feature Requests

Turns messy product feedback (app reviews, tickets, surveys) into a ranked list
of what customers are asking for.

## Structure
```
data/raw/         original review CSVs (git-ignored except sample)
data/processed/   sentences + labels produced by the pipeline
ml/               NLP pipeline (Python)
notebooks/        exploration + experiments
models/           saved classifiers (.joblib)
backend/          FastAPI service (Phase 4)
frontend/         React dashboard (Phase 5)
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Phase 1-2: try it right now
```bash
python -m ml.label_data data/raw/sample_reviews.csv
```

## Get real data
```bash
python -m ml.scrape_reviews com.spotify.music 5000
python -m ml.label_data data/raw/com.spotify.music.csv
```

## Roadmap
1. Data + exploration  <- you are here
2. Rule-based labeling + classifier (TF-IDF + Logistic Regression)
3. Phrase extraction + clustering into themes
4. FastAPI backend
5. React dashboard
6. Report + viva prep
