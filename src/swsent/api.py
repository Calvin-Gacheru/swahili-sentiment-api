"""FastAPI service: `uvicorn swsent.api:app --reload` then open http://localhost:8000"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from .drift import log_prediction
from .monitoring import text_stats, word_vocabulary

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/sentiment_swa.joblib"))
STATIC = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="Swahili Sentiment API", version="1.0.0",
              description="Sentiment for Swahili / Sheng / English tweets (AfriSenti).")
# Prometheus metrics (request counts, latency histograms) at GET /metrics.
Instrumentator().instrument(app).expose(app, include_in_schema=False)


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000,
                      examples=["Huduma ya leo imekuwa nzuri sana, asanteni!"])


class BatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256)


class Prediction(BaseModel):
    text: str
    label: str
    confidence: float
    scores: dict[str, float]


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    path = Path(os.getenv("MODEL_PATH", str(MODEL_PATH)))
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run `make train` first.")
    return joblib.load(path)


def _predict(texts: list[str]) -> list[Prediction]:
    bundle = load_bundle()
    pipe = bundle["pipeline"]
    probs = pipe.predict_proba(texts)
    classes = list(pipe.classes_)
    if "vocab" not in bundle:
        bundle["vocab"] = word_vocabulary(pipe)
    stats = text_stats(texts, bundle["vocab"])
    for (_, st), p in zip(stats.iterrows(), probs):
        # Log summary statistics only, never the raw text (privacy by design).
        log_prediction({"endpoint": "predict", "n_words": int(st.n_words),
                        "unk_rate": float(st.unk_rate), "label": classes[int(p.argmax())],
                        "confidence": float(p.max())})
    out = []
    for text, p in zip(texts, probs):
        i = int(p.argmax())
        out.append(Prediction(text=text, label=classes[i], confidence=round(float(p[i]), 4),
                              scores={c: round(float(s), 4) for c, s in zip(classes, p)}))
    return out


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> str:
    return STATIC.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    try:
        m = load_bundle()["metrics"]
        return {"status": "ok", "model": m["best_model"], "test_macro_f1": m["test_macro_f1"]}
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e


@app.post("/predict", response_model=Prediction)
def predict(body: TextIn) -> Prediction:
    return _predict([body.text])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(body: BatchIn) -> list[Prediction]:
    return _predict(body.texts)
