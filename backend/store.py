"""Loads the CSVs produced by the ML pipeline and answers dashboard queries."""
import json
import pandas as pd
from ml.config import PROCESSED_DIR, MODELS_DIR


class Store:
    def __init__(self):
        self.reload()

    def reload(self):
        self.requests = pd.read_csv(PROCESSED_DIR / "requests.csv", encoding="utf-8-sig")
        self.themes = pd.read_csv(PROCESSED_DIR / "themes.csv", encoding="utf-8-sig")
        self.sentences = pd.read_csv(PROCESSED_DIR / "labeled_sentences.csv")
        for df in (self.requests, self.sentences):
            df["date"] = pd.to_datetime(df["date"], errors="coerce")

        thr_file = MODELS_DIR / "threshold.json"
        self.threshold = json.loads(thr_file.read_text())["threshold"] if thr_file.exists() else 0.5

        # optional friendly names: data/processed/theme_names.json  ->  {"0": "Playlist tools", ...}
        names_file = PROCESSED_DIR / "theme_names.json"
        if names_file.exists():
            names = {int(k): v for k, v in json.loads(names_file.read_text(encoding="utf-8")).items()}
            self.themes["theme"] = [names.get(i, t) for i, t in zip(self.themes["theme_id"], self.themes["theme"])]
            self.requests["theme"] = [names.get(i, t) for i, t in zip(self.requests["theme_id"], self.requests["theme"])]

    # ---------- queries ----------
    def summary(self) -> dict:
        dates = self.requests["date"].dropna()
        return {
            "total_sentences": int(len(self.sentences)),
            "total_requests": int(len(self.requests)),
            "request_share": round(len(self.requests) / max(len(self.sentences), 1), 4),
            "n_themes": int(len(self.themes)),
            "threshold": self.threshold,
            "date_from": dates.min().strftime("%Y-%m-%d") if len(dates) else None,
            "date_to": dates.max().strftime("%Y-%m-%d") if len(dates) else None,
        }

    def themes_list(self) -> list[dict]:
        out = []
        for _, r in self.themes.sort_values("count", ascending=False).iterrows():
            out.append({
                "theme_id": int(r["theme_id"]), "theme": r["theme"], "count": int(r["count"]),
                "share": float(r["share"]), "examples": str(r["examples"]).split(" || "),
            })
        return out

    def trend(self, theme_id: int | None = None) -> list[dict]:
        req = self.requests if theme_id is None else self.requests[self.requests["theme_id"] == theme_id]
        req = req.dropna(subset=["date"])
        allsent = self.sentences.dropna(subset=["date"])
        per_req = req["date"].dt.to_period("M").astype(str).value_counts()
        per_all = allsent["date"].dt.to_period("M").astype(str).value_counts()
        months = sorted(per_all.index)
        return [{"month": m, "requests": int(per_req.get(m, 0)), "total_sentences": int(per_all[m])} for m in months]

    def requests_list(self, theme_id: int | None, q: str | None, limit: int, offset: int) -> dict:
        df = self.requests
        if theme_id is not None:
            df = df[df["theme_id"] == theme_id]
        if q:
            df = df[df["sentence"].str.contains(q, case=False, regex=False, na=False)]
        df = df.sort_values("p_request", ascending=False)
        page = df.iloc[offset: offset + limit]
        items = [{
            "row_id": int(r.row_id), "sentence": r.sentence, "p_request": round(float(r.p_request), 3),
            "theme_id": int(r.theme_id), "theme": r.theme,
            "date": r.date.strftime("%Y-%m-%d") if pd.notna(r.date) else None,
        } for r in page.itertuples()]
        return {"total": int(len(df)), "items": items}

    def breakdown(self) -> list[dict]:
        """Approximate split: 'feature_request' = model-detected; the rest come from the keyword rules."""
        s = self.sentences.copy()
        s["category"] = s["label"].replace({"feature_request": "other"})
        s.loc[s.index.isin(self.requests["row_id"]), "category"] = "feature_request"
        counts = s["category"].value_counts()
        return [{"category": k, "count": int(v)} for k, v in counts.items()]