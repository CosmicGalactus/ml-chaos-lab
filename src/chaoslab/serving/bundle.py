"""One model version with everything the platform needs to run it and to judge it, in one file."""

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import NamedTuple


def data_id(cards_file: str | Path) -> str:
    """Tells one dataset from another, by the card histories with which its stream begins."""
    return hashlib.sha256(Path(cards_file).read_bytes()).hexdigest()


class Bundle(NamedTuple):
    info: dict  # name, version, training run, dataset, threshold, test score and a few examples
    reference: dict  # what normal inputs and scores look like, for the drift check
    model: bytes  # written by joblib

    @property
    def version(self) -> str:
        return self.info["version"]

    def write(self, path: str | Path) -> None:
        """In one step, so nobody can ever read half of an old and half of a new model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".unfinished")
        with zipfile.ZipFile(unfinished, "w") as archive:
            archive.writestr("info.json", json.dumps(self.info, indent=2))
            archive.writestr("reference.json", json.dumps(self.reference))
            archive.writestr("model.joblib", self.model)
        os.replace(unfinished, path)

    @classmethod
    def read(cls, path: str | Path) -> "Bundle":
        with zipfile.ZipFile(path) as archive:
            return cls(
                info=json.loads(archive.read("info.json")),
                reference=json.loads(archive.read("reference.json")),
                model=archive.read("model.joblib"),
            )
