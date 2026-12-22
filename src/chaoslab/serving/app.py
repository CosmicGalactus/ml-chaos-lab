"""The fraud API: scores one transaction on request.

It reads card history but never changes it. The same purchase also travels through the stream,
where the worker records it, so recording it here as well would count it twice.

    uvicorn --factory chaoslab.serving.app:create_app
"""

import redis
from fastapi import FastAPI, HTTPException
from prometheus_client import make_asgi_app
from pydantic import BaseModel

from chaoslab import settings
from chaoslab.features.card import OutOfOrderError
from chaoslab.serving.card_store import CardStore, HistoryNotReadyError
from chaoslab.serving.schema import Transaction
from chaoslab.serving.scorer import Scorer


class Prediction(BaseModel):
    txn_id: str
    score: float
    alert: bool
    model_version: str


def create_app(scorer: Scorer | None = None, cards: CardStore | None = None) -> FastAPI:
    scorer = scorer or Scorer.load(settings.MODEL_DIR)
    cards = cards or CardStore(settings.REDIS_URL)
    app = FastAPI(title="ML Chaos Lab fraud API")
    app.mount("/metrics", make_asgi_app())  # lets Prometheus see whether the API is up

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": scorer.info["model"], "version": scorer.info["version"]}

    @app.post("/predict")
    def predict(transaction: Transaction) -> Prediction:
        txn = transaction.to_txn()
        try:
            features = cards.load([txn["card"]]).features(txn)
        except OutOfOrderError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except (HistoryNotReadyError, redis.RedisError) as error:
            # A score without history would look normal and be wrong, so refuse instead.
            raise HTTPException(status_code=503, detail="Card history is unavailable") from error
        return Prediction(txn_id=txn["txn_id"], **scorer.score([features])[0])

    return app
