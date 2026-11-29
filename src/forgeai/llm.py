"""LLM access layer: chat, schema-constrained JSON, native tool calls, cached embeddings.

The backend is swappable (`set_backend`) so the whole factory can run offline in tests.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from forgeai.budget import get_tracker
from forgeai.config import Settings, get_settings


class LLMError(RuntimeError):
    pass


@dataclass
class ChatResult:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class Backend(Protocol):
    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        schema: dict | None,
        tools: list[dict] | None,
        label: str,
    ) -> ChatResult: ...

    def embed(self, *, model: str, texts: list[str]) -> list[list[float]]: ...


class OllamaBackend:
    def __init__(self, settings: Settings) -> None:
        import ollama

        self._client = ollama.Client(host=settings.ollama_host, timeout=settings.llm_timeout_s)

    def chat(self, *, model, messages, temperature, schema, tools, label) -> ChatResult:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "options": {"temperature": temperature, "num_ctx": 8192, "num_predict": 1024},
        }
        if schema is not None:
            kwargs["format"] = schema
        if tools:
            kwargs["tools"] = tools
        started = time.monotonic()
        response = self._client.chat(**kwargs)
        message = response.message
        content = (message.content or "").strip()
        # Strict JSON schemas sometimes make small models emit empty content; fall back to free JSON mode.
        if schema is not None and not content and not (message.tool_calls or []):
            retry_kwargs = dict(kwargs)
            retry_kwargs["format"] = "json"
            response = self._client.chat(**retry_kwargs)
            message = response.message
            content = (message.content or "").strip()
        seconds = time.monotonic() - started
        calls = []
        for call in message.tool_calls or []:
            args = call.function.arguments
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"name": call.function.name, "arguments": dict(args or {})})
        return ChatResult(
            content=content,
            tool_calls=calls,
            input_tokens=int(response.prompt_eval_count or 0),
            output_tokens=int(response.eval_count or 0),
            seconds=seconds,
        )

    def embed(self, *, model, texts) -> list[list[float]]:
        response = self._client.embed(model=model, input=texts)
        return [list(v) for v in response.embeddings]


_backend: Backend | None = None
_backend_lock = threading.Lock()


def set_backend(backend: Backend | None) -> None:
    global _backend
    _backend = backend


def get_backend(settings: Settings | None = None) -> Backend:
    global _backend
    with _backend_lock:
        if _backend is None:
            _backend = OllamaBackend(settings or get_settings())
        return _backend


def _record(label: str, result: ChatResult) -> None:
    tracker = get_tracker()
    if tracker is not None:
        tracker.record(label, result.input_tokens, result.output_tokens, result.seconds)


def _call(
    messages: list[dict[str, Any]],
    *,
    label: str,
    temperature: float | None,
    model: str | None,
    schema: dict | None = None,
    tools: list[dict] | None = None,
    settings: Settings | None = None,
    retries: int = 2,
) -> ChatResult:
    s = settings or get_settings()
    backend = get_backend(s)
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            result = backend.chat(
                model=model or s.llm_model,
                messages=messages,
                temperature=s.llm_temperature if temperature is None else temperature,
                schema=schema,
                tools=tools,
                label=label,
            )
            _record(label, result)
            return result
        except Exception as exc:  # noqa: BLE001 - transient Ollama/runner errors are retried
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise LLMError(f"[{label}] LLM call failed after {retries + 1} attempts: {last}") from last


def chat(
    messages: list[dict[str, Any]],
    *,
    label: str = "chat",
    temperature: float | None = None,
    model: str | None = None,
    settings: Settings | None = None,
) -> str:
    result = _call(messages, label=label, temperature=temperature, model=model, settings=settings)
    if not result.content:
        raise LLMError(f"[{label}] empty response")
    return result.content


def chat_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict],
    *,
    label: str = "tools",
    temperature: float | None = None,
    model: str | None = None,
    settings: Settings | None = None,
) -> ChatResult:
    return _call(messages, label=label, temperature=temperature, model=model, tools=tools, settings=settings)


def extract_json(text: str) -> Any:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    if "{{" in text:
        text = text.replace("{{", "{").replace("}}", "}")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError(f"Could not parse JSON from model output: {text[:300]!r}")


def chat_json(
    messages: list[dict[str, Any]],
    *,
    schema: dict | None = None,
    label: str = "json",
    temperature: float | None = None,
    model: str | None = None,
    settings: Settings | None = None,
    validate: Callable[[Any], Any] | None = None,
    retries: int = 2,
) -> Any:
    """Schema-constrained JSON. `validate` may raise to trigger a repair retry."""
    attempt_messages = list(messages)
    last: Exception | None = None
    for _ in range(retries + 1):
        result = _call(
            attempt_messages,
            label=label,
            temperature=temperature,
            model=model,
            schema=schema if schema is not None else "json",  # type: ignore[arg-type]
            settings=settings,
        )
        try:
            if not (result.content or "").strip():
                raise ValueError("empty model output")
            data = extract_json(result.content)
            return validate(data) if validate else data
        except Exception as exc:  # noqa: BLE001 - parse/validation errors trigger a repair turn
            last = exc
            repair = [
                {
                    "role": "user",
                    "content": (
                        f"That reply was invalid ({str(exc)[:200]}). "
                        "Reply again with ONLY a single valid JSON object matching the schema. No prose."
                    ),
                }
            ]
            if (result.content or "").strip():
                repair = [{"role": "assistant", "content": result.content[:2000]}, *repair]
            # Drop tool-call history on later retries — small models often stall after tool turns.
            base = [m for m in messages if m.get("role") in ("system", "user")][-6:]
            attempt_messages = base + repair
    raise LLMError(f"[{label}] no valid JSON after {retries + 1} attempts: {last}")


# --------------------------------------------------------------------------- embeddings


_NOMIC_PREFIX = {"document": "search_document: ", "query": "search_query: "}


class _EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")
        self._lock = threading.Lock()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                batch = keys[i : i + 500]
                marks = ",".join("?" * len(batch))
                for key, blob in self._conn.execute(f"SELECT key, vec FROM emb WHERE key IN ({marks})", batch):
                    out[key] = np.frombuffer(blob, dtype=np.float32)
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO emb (key, vec) VALUES (?, ?)",
                [(k, v.astype(np.float32).tobytes()) for k, v in items.items()],
            )
            self._conn.commit()


_caches: dict[str, _EmbeddingCache] = {}


def _cache(settings: Settings) -> _EmbeddingCache | None:
    if getattr(get_backend(settings), "disable_cache", False):
        return None
    key = str(settings.cache_dir)
    if key not in _caches:
        _caches[key] = _EmbeddingCache(settings.cache_dir / "embeddings.sqlite")
    return _caches[key]


def embed(texts: list[str], *, kind: str = "document", settings: Settings | None = None) -> np.ndarray:
    """Return an (n, d) L2-normalised matrix. Uses nomic-style asymmetric prefixes when applicable."""
    s = settings or get_settings()
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    prefix = _NOMIC_PREFIX.get(kind, "") if "nomic" in s.embed_model else ""
    prepared = [prefix + t for t in texts]
    keys = [hashlib.sha256(f"{s.embed_model}\x00{t}".encode()).hexdigest() for t in prepared]
    cache = _cache(s)
    found = cache.get_many(keys) if cache else {}
    missing = [i for i, k in enumerate(keys) if k not in found]
    if missing:
        backend = get_backend(s)
        new: dict[str, np.ndarray] = {}
        for start in range(0, len(missing), 64):
            idx = missing[start : start + 64]
            try:
                vectors = backend.embed(model=s.embed_model, texts=[prepared[i] for i in idx])
            except Exception as exc:  # noqa: BLE001
                raise LLMError(
                    f"Embedding failed ({s.embed_model}); run `ollama pull {s.embed_model}`. {exc}"
                ) from exc
            for i, vec in zip(idx, vectors):
                new[keys[i]] = np.asarray(vec, dtype=np.float32)
        if cache:
            cache.put_many(new)
        found.update(new)
    matrix = np.vstack([found[k] for k in keys]).astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    return a @ b.T
