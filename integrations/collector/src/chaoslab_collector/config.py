"""Each configured project/environment owns a distinct bearer token."""

import os
from pathlib import Path
from secrets import compare_digest

from chaoslab_contracts.events import Environment, FeatureName, Identifier
from pydantic import BaseModel, ConfigDict, Field, SecretStr, TypeAdapter


class Project(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    project: Identifier
    environment: Environment
    features: frozenset[FeatureName] = Field(max_length=64)
    positive_class: str = Field(min_length=1)
    horizon_hours: int = Field(ge=0, le=24 * 3650)
    grace_hours: int = Field(ge=0, le=24 * 3650)
    min_samples: int = Field(ge=1)
    min_positives: int = Field(ge=1)
    min_coverage: float = Field(gt=0, le=1)
    token_env: str = Field(pattern=r"^CHAOSLAB_TOKEN_[A-Z0-9_]+$")


class Settings:
    def __init__(self, dsn: str, projects: list[Project], *, metrics_token: str = ""):
        if not dsn.strip() or not projects:
            raise ValueError("external database and project configuration required")
        self.dsn = SecretStr(dsn)
        self._access: dict[tuple[str, str], SecretStr] = {}
        self.projects: dict[tuple[str, str], Project] = {}
        for p in projects:
            key = p.project, p.environment
            token = os.environ[p.token_env]
            if not token.isascii() or len(token) < 32 or not token.isprintable() or " " in token:
                raise ValueError("expected a nonblank ASCII token of at least 32 characters")
            if key in self.projects or any(
                token == s.get_secret_value() for s in self._access.values()
            ):
                raise ValueError("each project/environment needs a unique key and token")
            self.projects[key] = p
            self._access[key] = SecretStr(token)

        if metrics_token and (
            len(metrics_token) < 32
            or not metrics_token.isascii()
            or not metrics_token.isprintable()
            or " " in metrics_token
            or self.resolve(metrics_token) is not None
        ):
            raise ValueError("use a separate high-entropy token for metrics")
        self._metrics_token = SecretStr(metrics_token)

    def can_scrape(self, token: str) -> bool:
        secret = self._metrics_token.get_secret_value()
        return bool(secret) and token.isascii() and compare_digest(token, secret)

    def resolve(self, token: str) -> Project | None:
        for key, expected in self._access.items():
            if token.isascii() and compare_digest(token, expected.get_secret_value()):
                return self.projects[key]
        return None

    @classmethod
    def load(cls):
        content = Path(os.environ["EXTERNAL_PROJECTS_FILE"]).read_bytes()
        return cls(
            os.environ["EXTERNAL_DATABASE_URL"],
            TypeAdapter(list[Project]).validate_json(content),
            metrics_token=os.getenv("EXTERNAL_METRICS_TOKEN", ""),
        )
