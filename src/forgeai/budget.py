"""Token / latency budget for a factory run.

Adapted from tathadn/multi-agent-codegen `utils/budget.py` (MIT). Local models cost no money, so the
budget is expressed in tokens and wall-clock seconds instead of USD.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetTracker:
    limit_tokens: int
    limit_seconds: float
    started_at: float = field(default_factory=time.monotonic)
    input_tokens: int = 0
    output_tokens: int = 0
    llm_seconds: float = 0.0
    calls: int = 0
    by_stage: dict[str, dict[str, float]] = field(default_factory=dict)

    def record(self, stage: str, input_tokens: int, output_tokens: int, seconds: float) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.llm_seconds += seconds
        self.calls += 1
        bucket = self.by_stage.setdefault(stage, {"calls": 0, "input": 0, "output": 0, "seconds": 0.0})
        bucket["calls"] += 1
        bucket["input"] += input_tokens
        bucket["output"] += output_tokens
        bucket["seconds"] += seconds

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def elapsed(self) -> float:
        return time.monotonic() - self.started_at

    def remaining_tokens(self) -> int:
        return max(0, self.limit_tokens - self.total_tokens)

    def remaining_seconds(self) -> float:
        return max(0.0, self.limit_seconds - self.elapsed())

    def exhausted(self) -> bool:
        return self.remaining_tokens() == 0 or self.remaining_seconds() == 0.0

    def can_afford(self, tokens: int, seconds: float) -> bool:
        return tokens <= self.remaining_tokens() and seconds <= self.remaining_seconds()

    def snapshot(self) -> dict[str, float]:
        return {"tokens": self.total_tokens, "seconds": self.elapsed(), "calls": self.calls}

    def summary(self) -> dict:
        return {
            "limit_tokens": self.limit_tokens,
            "limit_seconds": self.limit_seconds,
            "total_tokens": self.total_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "llm_seconds": round(self.llm_seconds, 1),
            "wall_seconds": round(self.elapsed(), 1),
            "calls": self.calls,
            "by_stage": {
                k: {kk: (round(vv, 1) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                for k, v in sorted(self.by_stage.items())
            },
        }


_tracker: BudgetTracker | None = None


def get_tracker() -> BudgetTracker | None:
    return _tracker


def set_tracker(tracker: BudgetTracker | None) -> None:
    global _tracker
    _tracker = tracker
