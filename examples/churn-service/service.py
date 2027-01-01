"""Synthetic 30-day subscription cancellation classifier."""

import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from random import Random
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from sklearn.linear_model import LogisticRegression

VERSION = "subscription-v1"


class Subscription(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    months_active: int = Field(strict=True, ge=0, le=1200)
    monthly_fee: float = Field(strict=True, ge=0, le=1e6)
    plan: Literal["monthly", "annual"]
    inference_id: UUID = Field(default_factory=uuid4)
    occurred_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))

    def vector(self):
        return [self.months_active / 24, self.monthly_fee / 100, int(self.plan == "monthly")]


def train():
    rng = Random(42)
    rows = [
        [rng.randrange(72) / 24, rng.randrange(10, 160) / 100, rng.randrange(2)] for _ in range(600)
    ]
    labels = [
        int(price + monthly * 0.55 - age * 0.45 + rng.gauss(0, 0.5) > 0.7)
        for age, price, monthly in rows
    ]
    return LogisticRegression(random_state=42).fit(rows, labels)


def telemetry():
    if os.getenv("CHURN_TELEMETRY", "off") != "on":
        return None
    from chaoslab_sdk import ChaosClient

    return ChaosClient(
        endpoint=os.environ["CHURN_COLLECTOR"],
        token=os.environ["CHAOSLAB_TOKEN_CHURN"],
        project="customer-churn",
        environment="staging",
        allowed_features={"tenure_months", "monthly_charges", "plan"},
        queue_size=int(os.getenv("CHURN_QUEUE_SIZE", "2000")),
        flush_interval=0.25,
    )


def create_app():
    model = train()

    @asynccontextmanager
    async def lifespan(app):
        app.state.client = telemetry()
        try:
            yield
        finally:
            if app.state.client is not None:
                app.state.client.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health():
        client = app.state.client
        return {"version": VERSION, "telemetry": client.stats() if client else None}

    @app.post("/score")
    def score(row: Subscription):
        probability = float(model.predict_proba([row.vector()])[0, 1])
        decision = int(probability >= 0.5)
        event_id = str(row.inference_id)
        if app.state.client is not None:
            app.state.client.log_prediction(
                event_id=event_id,
                occurred_at=row.occurred_at,
                model_version=VERSION,
                score=probability,
                predicted_class=decision,
                threshold=0.5,
                features={
                    "tenure_months": row.months_active,
                    "monthly_charges": row.monthly_fee,
                    "plan": row.plan,
                },
            )
        return {
            "inference_id": event_id,
            "version": VERSION,
            "result": {"churn_probability": probability, "will_leave": decision},
        }

    return app
