"""Vercel entrypoint for the hotel reservation prediction API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Hotel Reservation ML API", version="1.0.0")

_system = None


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1, max_length=1000)
    threshold: float | None = Field(default=None, ge=0, le=1)
    with_clusters: bool = True


def _get_system():
    global _system
    if _system is None:
        from hotel_ml.inference import HotelMLSystem

        _system = HotelMLSystem(Path(__file__).resolve().parent)
    return _system


@app.get("/")
def root():
    return FileResponse(Path(__file__).resolve().parent / "static" / "index.html")


@app.get("/schema")
def input_schema():
    import json

    schema_path = Path(__file__).resolve().parent / "schema.json"
    with schema_path.open(encoding="utf-8") as schema_file:
        return json.load(schema_file)


@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
@app.post("/api/predict")
def predict(request: PredictionRequest):
    import pandas as pd

    system = _get_system()
    from hotel_ml.inference import InputValidationError

    try:
        output, report = system.predict(
            pd.DataFrame(request.records),
            cls_model="Random Forest",
            reg_model="Random Forest",
            threshold=request.threshold,
            with_clusters=request.with_clusters,
        )
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    import json

    return {
        "predictions": json.loads(output.to_json(orient="records")),
        "report": report,
    }
