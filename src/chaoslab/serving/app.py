"""The fraud API.

    uvicorn --factory chaoslab.serving.app:create_app
"""

import os
from datetime import date
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, NaiveDatetime

from chaoslab.features.card import OutOfOrderError
from chaoslab.serving.scorer import Scorer

Text = Annotated[str, Field(min_length=1, max_length=64)]
Latitude = Annotated[float, Field(ge=-90, le=90)]
Longitude = Annotated[float, Field(ge=-180, le=180)]


class Transaction(BaseModel):
    txn_id: Text
    ts: NaiveDatetime  # local time without a zone, like the training data
    card: Text
    amount: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    category: Text
    home_lat: Latitude
    home_long: Longitude
    merch_lat: Latitude
    merch_long: Longitude
    dob: date


class Prediction(BaseModel):
    txn_id: str
    score: float
    alert: bool
    model_version: str


def create_app(scorer: Scorer | None = None) -> FastAPI:
    scorer = scorer or Scorer.load(os.environ.get("MODEL_DIR", "models/serving"))
    app = FastAPI(title="ML Chaos Lab fraud API")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": scorer.info["model"], "version": scorer.info["version"]}

    @app.post("/predict")
    def predict(transaction: Transaction) -> Prediction:
        txn = transaction.model_dump()
        txn["ts"], txn["dob"] = pd.Timestamp(txn["ts"]), pd.Timestamp(txn["dob"])
        try:
            return Prediction(**scorer.score(txn))
        except OutOfOrderError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    return app
