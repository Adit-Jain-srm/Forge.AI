"""Shared helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from forgeai.config import Settings, get_settings


def load_prompt(name: str, *, settings: Settings | None = None) -> str:
    s = settings or get_settings()
    path = s.prompts_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt file: {path}")
    return path.read_text(encoding="utf-8")


def fill(template: str, **values: Any) -> str:
    """Substitute only the named {placeholders}; literal JSON braces in prompts stay untouched."""
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data.model_dump(mode="json") if hasattr(data, "model_dump") else data
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def rng(seed: int) -> random.Random:
    return random.Random(seed)


def slugify(text: str, max_len: int = 40) -> str:
    out = "".join(ch.lower() if ch.isalnum() else "_" for ch in text).strip("_")
    while "__" in out:
        out = out.replace("__", "_")
    return out[:max_len] or "agent"
