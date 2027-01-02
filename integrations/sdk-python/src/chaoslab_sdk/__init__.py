"""Log external predictions without placing the collector on the inference path."""

from .client import ChaosClient, LogResult

__all__ = ["ChaosClient", "LogResult"]
