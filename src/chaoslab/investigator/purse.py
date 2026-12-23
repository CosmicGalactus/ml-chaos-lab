"""What the AI may cost. It is counted here, because a bill at the end of the month comes too late.

Before a request is sent, the most that it could cost is written to a file. When the answer is there, a
second line corrects that. So a request counts even if the program dies in the middle, and several programs
at once cannot spend the same money. The file outlives the platform, so erasing that does not start the
count again.
"""

import fcntl
import json
import math
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[3] / "experiments/ai_costs.jsonl"  # the same from every folder
# Dollars for a million tokens: input, output, input read from the cache. Writing to the cache costs a
# quarter more than input. From Anthropic's price list in December 2026.
PRICES = {
    "claude-opus-5-6": (4.0, 20.0, 0.20),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10),
}
CHARACTERS = 2  # at least so many make a token. Usually it is three or four, so this is on the safe side.


class NoMoneyError(RuntimeError):
    """The request could cost more than is left."""


class Purse:
    def __init__(self, model: str, limit: float, ledger: Path = LEDGER) -> None:
        if model not in PRICES:
            raise ValueError(f"The price of {model} is not known, see src/chaoslab/investigator/purse.py")
        if not math.isfinite(limit):
            raise ValueError(f"{limit} is no limit")
        self.model, self.limit, self.ledger = model, limit, ledger

    def spent(self) -> float:
        lines = self.ledger.read_text().splitlines() if self.ledger.exists() else []
        try:
            return sum(json.loads(line)["dollars"] for line in lines if line)
        except (ValueError, KeyError, TypeError) as error:
            raise NoMoneyError(f"{self.ledger.name} cannot be read, so nobody knows what is left") from error

    def reserve(self, characters: int, max_tokens: int) -> float:
        """Before a request: write down the most that it could cost, and return it."""
        new, answer, _ = PRICES[self.model]
        worst = (characters / CHARACTERS * new * 1.25 + max_tokens * answer) / 1e6
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a") as file:
            fcntl.flock(file, fcntl.LOCK_EX)  # one program after the other, until the file is closed
            left = self.limit - self.spent()
            if not worst <= left:
                raise NoMoneyError(
                    f"the next request could cost up to ${worst:.2f}, and ${max(left, 0):.2f} of ${self.limit:.2f}"
                    " is left (AI_LIMIT_DOLLARS)"
                )
            self._write(file, worst)
        return worst

    def settle(self, reserved: float, usage=None) -> float:
        """After it: what it has really cost. Without `usage` it was refused, and that is free."""
        dollars = 0.0
        if usage:
            new, answer, cached = PRICES[self.model]
            written, read = usage.cache_creation_input_tokens or 0, usage.cache_read_input_tokens or 0
            dollars = (
                usage.input_tokens * new + written * new * 1.25 + read * cached + usage.output_tokens * answer
            ) / 1e6
        with self.ledger.open("a") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            self._write(file, dollars - reserved)
        return dollars

    def _write(self, file, dollars: float) -> None:
        file.write(json.dumps({"model": self.model, "dollars": dollars}) + "\n")
        file.flush()
