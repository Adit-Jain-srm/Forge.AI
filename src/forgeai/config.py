"""Runtime configuration. Free/local defaults only; every value can be overridden by env vars."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


class Settings(BaseModel):
    llm_model: str = Field(default_factory=lambda: _env("FORGEAI_LLM_MODEL", "qwen2.5:3b"))
    judge_model: str = Field(default_factory=lambda: _env("FORGEAI_JUDGE_MODEL", ""))
    embed_model: str = Field(default_factory=lambda: _env("FORGEAI_EMBED_MODEL", "nomic-embed-text"))
    ollama_host: str = Field(default_factory=lambda: _env("OLLAMA_HOST", "http://127.0.0.1:11434"))
    cache_dir: Path = Field(
        default_factory=lambda: Path(_env("FORGEAI_CACHE_DIR", str(Path.home() / ".cache" / "forgeai")))
    )

    max_intake_questions: int = 5
    max_optimizer_iterations: int = 3
    min_eval_cases: int = 20
    eval_targets: dict[str, int] = Field(
        default_factory=lambda: {"answerable": 16, "out_of_scope": 8, "cross_doc": 3, "ambiguous": 3}
    )
    holdout_fraction: float = 0.33
    tournament_variants: int = 3
    tournament_cases: int = 10

    llm_temperature: float = 0.2
    llm_timeout_s: float = 180.0
    budget_tokens: int = Field(default_factory=lambda: int(_env("FORGEAI_BUDGET_TOKENS", "3000000")))
    budget_seconds: float = Field(default_factory=lambda: float(_env("FORGEAI_BUDGET_SECONDS", "5400")))
    seed: int = 7

    def effective_judge_model(self) -> str:
        return self.judge_model or self.llm_model

    def package_root(self) -> Path:
        return Path(__file__).resolve().parent

    def prompts_dir(self) -> Path:
        return self.package_root() / "prompts"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
