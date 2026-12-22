"""
FastAPI backend.   Run from the project root:

    uvicorn backend.main:app --reload --port 8000

Then open http://localhost:8000/docs to try every endpoint.
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.store import Store
from backend.analyzer import Analyzer
from backend.bulk import read_feedback_csv

app = FastAPI(title="Feature Request Analytics")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = Store()
analyzer = Analyzer(store)


class AnalyzeIn(BaseModel):
    text: str


class CsvIn(BaseModel):
    csv: str
    column: str | None = None


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/summary")
def summary():
    return store.summary()


@app.get("/api/themes")
def themes():
    return store.themes_list()


@app.get("/api/trend")
def trend(theme_id: int | None = None):
    return store.trend(theme_id)


@app.get("/api/breakdown")
def breakdown():
    return store.breakdown()


@app.get("/api/requests")
def requests(theme_id: int | None = None, q: str | None = None,
             limit: int = Query(25, ge=1, le=200), offset: int = Query(0, ge=0)):
    return store.requests_list(theme_id, q, limit, offset)


@app.post("/api/analyze")
def analyze(body: AnalyzeIn):
    return {"results": analyzer.analyze(body.text)}


@app.post("/api/analyze_csv")
def analyze_csv(body: CsvIn):
    try:
        texts, column, columns, truncated = read_feedback_csv(body.csv, body.column)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result = analyzer.analyze_bulk(texts)
    result.update({"column": column, "columns": columns, "truncated": truncated})
    return result


@app.post("/api/reload")
def reload_data():
    """Call this after re-running ml.extract_themes so the API picks up the new CSVs."""
    store.reload()
    analyzer._encoder = None
    return {"status": "reloaded"}