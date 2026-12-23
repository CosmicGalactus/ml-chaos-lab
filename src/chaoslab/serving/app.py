"""The fraud API: scores one transaction on request. It also serves the control room, the page at /.

It reads card history but never changes it. The same purchase also travels through the stream,
where the worker records it, so recording it here as well would count it twice.

    uvicorn --factory chaoslab.serving.app:create_app
"""

from pathlib import Path

import psycopg
import redis
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import make_asgi_app
from pydantic import BaseModel

from chaoslab import settings
from chaoslab.control_room import story
from chaoslab.features.card import OutOfOrderError
from chaoslab.serving.card_store import CardStore, HistoryNotReadyError
from chaoslab.serving.releases import Release, connect, load_model, newest
from chaoslab.serving.router import Router
from chaoslab.serving.schema import Transaction

LIMIT = "5s"  # for everything that one request asks PostgreSQL
PAGE = Path(story.__file__).parent / "page"
PAGE_RULES = {
    # The page loads nothing from anywhere else, runs no script but its own, and no website can show it as its own.
    "Content-Security-Policy": "default-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-cache",  # after an update, the browser must not go on with the old files
}


class Prediction(BaseModel):
    txn_id: str
    score: float
    alert: bool
    model_version: str


def create_app(cards: CardStore | None = None, database_url: str | None = None) -> FastAPI:
    cards = cards or CardStore(settings.REDIS_URL)
    database_url = database_url or settings.DATABASE_URL
    app, router = FastAPI(title="ML Chaos Lab fraud API", redoc_url=None), Router()
    app.mount("/metrics", make_asgi_app())  # lets Prometheus see whether the API is up
    # Otherwise a website could give this computer a name of its own, and read the answers.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "api"])

    @app.middleware("http")
    async def protect(request: Request, call_next):
        response = await call_next(request)
        if request.url.path != "/docs":  # this one needs a script from the internet
            response.headers.update(PAGE_RULES)
        return response

    @app.exception_handler(RequestValidationError)
    def refuse(_request: Request, error: RequestValidationError) -> JSONResponse:
        """Name the broken fields without repeating their values: JSON cannot express NaN."""
        fields = [{key: e[key] for key in ("loc", "msg", "type")} for e in error.errors()]
        return JSONResponse({"detail": fields}, status_code=422)

    @app.get("/health")
    def health() -> dict:
        try:
            with connect(database_url, LIMIT) as connection:
                release = _running(connection)
        except psycopg.Error as error:
            raise HTTPException(status_code=503, detail="PostgreSQL is unavailable") from error
        return {"status": "ok", "champion": release.champion, "canary": release.canary}

    @app.get("/status")
    def status() -> dict:
        """Everything that the control room shows. It says nothing about single purchases or cards."""
        try:
            with connect(database_url, LIMIT) as connection:
                return story.tell(connection)
        except psycopg.Error as error:
            raise HTTPException(status_code=503, detail="PostgreSQL is unavailable") from error

    @app.post("/predict")
    def predict(transaction: Transaction) -> Prediction:
        """Answers like the stream worker would, with the same release and the same split. Only the limit of
        purchases a day for one card, which keeps the worker fast, does not hold here.

        It asks PostgreSQL each time which release runs. An answer from memory could come from a
        model that was rolled back a moment ago.

        It knows a card's purchases only as far as the worker has read them.
        """
        txn = transaction.to_txn()
        try:
            history = cards.load([txn["card"]])
            with connect(database_url, LIMIT) as connection:
                release = _running(connection)
                # It may have come through the stream already. Then it is part of this history, and
                # a second score would count it as its own past. The worker stores predictions
                # before histories, so the first answer is certainly there.
                stored = connection.execute(
                    "SELECT score, alert, model_version FROM predictions WHERE txn_id = %s",
                    [txn["txn_id"]],
                ).fetchone()
                if stored is None:
                    [answer] = router.answer(
                        release, lambda version: load_model(connection, version),
                        [(txn["txn_id"], history.features(txn))],
                    )
                    stored = answer[:3]
        except OutOfOrderError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except (HistoryNotReadyError, redis.RedisError) as error:
            # A score without history would look normal and be wrong, so refuse instead.
            raise HTTPException(status_code=503, detail="Card history is unavailable") from error
        except psycopg.Error as error:
            raise HTTPException(status_code=503, detail="PostgreSQL is unavailable") from error
        return Prediction(txn_id=txn["txn_id"], **dict(zip(("score", "alert", "model_version"), stored)))

    app.mount("/", StaticFiles(directory=PAGE, html=True))  # last, because it takes whatever is left
    return app


def _running(connection: psycopg.Connection) -> Release:
    release = newest(connection)
    if release is None:
        raise HTTPException(status_code=503, detail="No model has been released yet")
    return release
