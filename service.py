"""HTTP service around the document classifier.

Run it with:  uvicorn service:app --port 8000
Docs are served at /docs once it is up.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import drift
import logstore
from classifier import MODEL_PATH, DocumentClassifier
from extractor import extract

log = logging.getLogger("doc_api")

MIN_CHARS = 20


class DocumentIn(BaseModel):
    text: str = Field(min_length=MIN_CHARS, max_length=200_000)


class Result(BaseModel):
    label: str
    confidence: float
    uncertain: bool
    probabilities: dict[str, float]
    parties: list[str]
    dates: list[str]
    amounts: list[str]
    latency_ms: float


def create_app(model: DocumentClassifier | None = None, db: Path | str | None = None,
               api_key: str | None = None) -> FastAPI:
    """Build the app. Tests pass in their own model, database and key."""
    db = db or logstore.DEFAULT_DB
    key = api_key if api_key is not None else os.environ.get("API_KEY")
    state: dict[str, DocumentClassifier] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["model"] = model or DocumentClassifier.load(MODEL_PATH)
        logstore.init(db)
        log.info("model loaded, %d classes", len(state["model"].pipeline.classes_))
        yield

    app = FastAPI(title="Document classifier API", version="1.0.0", lifespan=lifespan)

    def check_key(x_api_key: str | None = Header(default=None)) -> None:
        if key and x_api_key != key:
            raise HTTPException(status_code=401, detail="Missing or wrong API key.")

    @app.get("/health")
    def health() -> dict:
        classes = [str(c) for c in state["model"].pipeline.classes_]
        return {"status": "ok", "classes": classes}

    @app.post("/classify", response_model=Result, dependencies=[Depends(check_key)])
    def classify(doc: DocumentIn) -> Result:
        if len(doc.text.strip()) < MIN_CHARS:
            raise HTTPException(status_code=422, detail=f"Send at least {MIN_CHARS} characters of text.")
        start = time.perf_counter()
        pred = state["model"].predict(doc.text)
        found = extract(doc.text)
        latency = (time.perf_counter() - start) * 1000

        logstore.log_request(pred.final_label, pred.confidence, pred.is_uncertain, len(doc.text), latency, db)
        log.info("classified as %s (%.2f) in %.1f ms", pred.final_label, pred.confidence, latency)
        return Result(
            label=pred.final_label,
            confidence=round(pred.confidence, 4),
            uncertain=pred.is_uncertain,
            probabilities={k: round(v, 4) for k, v in pred.probabilities.items()},
            parties=found.parties,
            dates=found.dates,
            amounts=found.amounts,
            latency_ms=round(latency, 2),
        )

    @app.get("/stats", dependencies=[Depends(check_key)])
    def stats() -> dict:
        return logstore.summary(db)

    @app.get("/alerts", dependencies=[Depends(check_key)])
    def alerts() -> list[dict]:
        return [a.__dict__ for a in drift.check(logstore.load(db))]

    return app


app = create_app() if MODEL_PATH.exists() else None
