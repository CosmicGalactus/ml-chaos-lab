"""External telemetry only. No dependency on the simulator or its recovery controller."""

import json
from datetime import UTC, datetime
from threading import BoundedSemaphore
from time import monotonic
from typing import Annotated, Any

import psycopg
from chaoslab_contracts import LabelEvent, PredictionEvent
from chaoslab_contracts.events import Environment, Identifier, Timestamp
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import store
from .config import Project, Settings
from .summary import evaluate

MAX_ITEM = 64 * 1024
BATCH_PATH = "/api/v1/events/batch"
bearer = HTTPBearer(auto_error=False)


class Batch(BaseModel):
    """Each item has a kind (prediction or label) and an event object."""

    model_config = ConfigDict(extra="forbid")
    items: list[Any] = Field(min_length=1, max_length=100)


class LimitBody:
    """Count actual streamed bytes, including requests without Content-Length."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        remaining = 1024**2 if scope["path"] == BATCH_PATH else MAX_ITEM

        async def bounded():
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413, "payload too large")
            return message

        await self.app(scope, bounded, send)


def _allowed(event: store.Record, project: Project) -> bool:
    return (event.project, event.environment) == (project.project, project.environment) and (
        not isinstance(event, PredictionEvent) or project.features.issuperset(event.features)
    )


def _decode(item: Any) -> store.Record:
    if not isinstance(item, dict) or item.keys() != {"kind", "event"}:
        raise ValueError("invalid item")
    match item["kind"]:
        case "prediction":
            return PredictionEvent.model_validate(item["event"])
        case "label":
            return LabelEvent.model_validate(item["event"])
        case _:
            raise ValueError("invalid kind")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.load()
    dsn = settings.dsn.get_secret_value()
    app = FastAPI(title="ML Chaos Lab external collector", version="1")
    registry = CollectorRegistry()
    writes = Counter("external_events", "Results by HTTP status", ["status"], registry=registry)
    errors = Counter("external_database_errors", "Database failures", registry=registry)
    duration = Histogram("external_request_seconds", "HTTP request duration", registry=registry)
    label_counts = Gauge(
        "external_last_summary_labels",
        "Counts in the last requested summary",
        ["project", "environment", "kind"],
        registry=registry,
    )
    capacity = BoundedSemaphore(16)
    app.add_middleware(LimitBody)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        limited = request.url.path.startswith("/api/")
        if limited and not capacity.acquire(blocking=False):
            return JSONResponse(
                {"detail": "collector busy"}, status_code=429, headers={"Retry-After": "1"}
            )
        start = monotonic()
        try:
            return await call_next(request)
        finally:
            if limited:
                capacity.release()
            duration.observe(monotonic() - start)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, _exc):
        if request.method == "POST":
            writes.labels("422").inc()
        return JSONResponse({"detail": "invalid request"}, status_code=422)

    @app.exception_handler(psycopg.Error)
    async def unavailable(_request, _exc):
        errors.inc()
        return JSONResponse({"detail": "database unavailable"}, status_code=503)

    def authorize(auth: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> Project:
        project = settings.resolve(auth.credentials) if auth else None
        if project is None:
            raise HTTPException(
                401, "authorization required", headers={"WWW-Authenticate": "Bearer"}
            )
        return project

    def save(items: dict[int, store.Record], results: dict[int, int]):
        if items:
            with store.connect(dsn) as db:
                results.update(store.write(db, items))
        for code in results.values():
            writes.labels(str(code)).inc()
        return results

    def single(event, project, response):
        if not _allowed(event, project):
            writes.labels("403").inc()
            raise HTTPException(403, "outside project policy")
        code = save({0: event}, {})[0]
        response.status_code = code
        return {
            "event_id": event.event_id,
            "status": {201: "created", 200: "duplicate", 409: "conflict"}[code],
        }

    @app.post("/api/v1/predictions", status_code=201)
    def prediction(
        event: PredictionEvent, response: Response, project: Annotated[Project, Depends(authorize)]
    ):
        return single(event, project, response)

    @app.post("/api/v1/labels", status_code=201)
    def label(
        event: LabelEvent, response: Response, project: Annotated[Project, Depends(authorize)]
    ):
        return single(event, project, response)

    @app.post(BATCH_PATH)
    def batch(body: Batch, project: Annotated[Project, Depends(authorize)]):
        valid, results = {}, {}
        for index, item in enumerate(body.items):
            try:
                event = _decode(item)
                size = len(json.dumps(item["event"], ensure_ascii=False).encode())
            except (ValueError, ValidationError):
                results[index] = 422
                continue
            if size > MAX_ITEM:
                results[index] = 413
            elif not _allowed(event, project):
                results[index] = 403
            else:
                valid[index] = event
        save(valid, results)
        return {"results": [{"index": i, "status": results[i]} for i in range(len(body.items))]}

    @app.get("/api/v1/projects/{project}/summary")
    def summary(
        project: Identifier,
        environment: Environment,
        model_version: Identifier,
        start: Timestamp,
        end: Timestamp,
        access: Annotated[Project, Depends(authorize)],
        as_of: Timestamp | None = None,
    ):
        if (project, environment) != (access.project, access.environment):
            raise HTTPException(403, "outside project policy")
        now = datetime.now(UTC)
        as_of = as_of or now
        if start >= end or as_of > now:
            raise HTTPException(422, "invalid window or future evaluation time")
        try:
            rows, unmatched = store.window(dsn, access, model_version, start, end, as_of)
        except store.WindowTooLarge as exc:
            raise HTTPException(
                422, f"narrow the window to at most {store.MAX_WINDOW_ROWS} predictions"
            ) from exc
        stats = evaluate(access, rows, as_of)
        label_counts.labels(project, environment, "late").set(stats["late_labels"])
        label_counts.labels(project, environment, "unmatched").set(unmatched)
        return {
            "project": project,
            "environment": environment,
            "model_version": model_version,
            "start": start,
            "end": end,
            "as_of": as_of,
            "positive_class": access.positive_class,
            "project_unmatched_labels": unmatched,
            **stats,
        }

    @app.get("/health/live")
    def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready():
        with store.connect(dsn) as db:
            store.ready(db)
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    def metrics(auth: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
        if auth is None or not settings.can_scrape(auth.credentials):
            raise HTTPException(
                401, "metrics authorization required", headers={"WWW-Authenticate": "Bearer"}
            )
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app
