import re
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

Key = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")]
Path = Annotated[
    str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$", max_length=256)
]
Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,55}-staging$")]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class ResponseFields(Config):
    score: Path
    predicted_class: Path
    model_version: Path


class Target(Config):
    name: Name
    environment: Literal["staging"]
    stateless: bool
    side_effects_disabled: bool
    telemetry_disabled: bool
    base_url: str
    predict_path: str = Field(pattern=r"^(/[A-Za-z0-9_-]+)+$")
    method: Literal["POST"] = "POST"
    timeout_seconds: float = Field(default=2, gt=0, le=30)
    max_concurrency: int = Field(default=4, ge=1, le=16)
    requests_per_second: float = Field(default=10, gt=0, le=100)
    request_fields: dict[Key, Key] = Field(max_length=64)
    response_fields: ResponseFields
    rejection_codes: list[Literal[400, 422]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_target(self):
        if not (self.stateless and self.side_effects_disabled and self.telemetry_disabled):
            raise ValueError("requires a stateless, isolated, telemetry-free replica")
        url = urlsplit(self.base_url)
        if (
            not re.fullmatch(
                r"https?://(127\.0\.0\.1|[a-z][a-z0-9-]*-replica)(:[0-9]{1,5})?", self.base_url
            )
            or url.port == 0
        ):
            raise ValueError("expected loopback or an isolated replica service origin")
        if re.search(r"(^|[/-])prod(uction)?-", self.name) or re.search(
            r"/(.*-)?prod(uction)?-", self.base_url
        ):
            raise ValueError("production targets are forbidden")
        if "monthly_charges" not in self.request_fields or len(
            set(self.request_fields.values())
        ) != len(self.request_fields):
            raise ValueError("map monthly_charges and use unique request keys")
        if len(set(self.response_fields.model_dump().values())) != 3:
            raise ValueError("response paths must be distinct")
        return self


class Registry(Config):
    approved_origins: list[str]
    targets: list[Target]

    def resolve(self, name: str) -> Target:
        matches = [t for t in self.targets if t.name == name]
        if len(matches) != 1 or matches[0].base_url not in self.approved_origins:
            raise ValueError("unknown, ambiguous or unapproved target")
        return matches[0]


class Experiment(Config):
    target: Name
    seed: int = 42
    fraction: float = Field(default=0.3, ge=0, le=1)
    max_calls: int = Field(default=200, ge=2, le=10000)
    max_seconds: float = Field(default=60, gt=0, le=3600)
    max_errors: int = Field(default=5, ge=1, le=100)
    min_affected_pairs: int = Field(default=3, ge=1)


class Row(Config):
    features: dict[Key, int | float | str | bool | None] = Field(max_length=64)
    actual_class: int | None = Field(default=None, ge=0, le=1)
