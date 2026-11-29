"""Tool registry. Every tool is free/keyless and exposed to the agent via native tool calling."""

from __future__ import annotations

import ast
import csv
import math
import operator
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

import httpx


@dataclass
class ToolContext:
    csv_paths: list[Path] = field(default_factory=list)
    http_timeout: float = 12.0


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    when_to_use: str
    parameters: dict[str, Any]
    execute: Callable[..., str]

    def ollama_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


# --------------------------------------------------------------------------- csv_lookup


def _csv_lookup(ctx: ToolContext, query: str = "", column: str | None = None, **_: Any) -> str:
    if not ctx.csv_paths:
        return "ERROR: no CSV files are attached to this agent."
    terms = [t for t in re.findall(r"[a-z0-9][a-z0-9\-\.]*", (query or "").lower()) if len(t) > 1]
    if not terms:
        return "ERROR: empty query."
    scored: list[tuple[float, str]] = []
    for path in ctx.csv_paths:
        try:
            with path.open(newline="", encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    cells = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
                    haystack = (cells.get(column, "") if column else " ".join(cells.values())).lower()
                    hits = sum(1 for t in terms if t in haystack)
                    if hits:
                        line = f"[{path.name}] " + " | ".join(f"{k}={v}" for k, v in cells.items())
                        scored.append((hits / len(terms), line))
        except OSError as exc:
            return f"ERROR: cannot read {path.name}: {exc}"
    if not scored:
        return f"No rows matched {query!r}."
    scored.sort(key=lambda x: -x[0])
    best = scored[0][0]
    rows = [line for score, line in scored if score >= best * 0.99][:8]
    return "Matching rows:\n" + "\n".join(f"- {r}" for r in rows)


# --------------------------------------------------------------------------- calculator

_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNOPS: dict[type, Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("exponent too large")
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
        return _UNOPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def _calculator(ctx: ToolContext, expression: str = "", **_: Any) -> str:
    expr = (expression or "").replace(",", "").replace("×", "*").strip()
    expr = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", " * ", expr)
    if not expr:
        return "ERROR: empty expression."
    try:
        value = _eval_node(ast.parse(expr, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return f"ERROR: cannot evaluate {expression!r}: {exc}"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "ERROR: non-finite result."
        value = round(value, 6)
    return f"{expression} = {value}"


# --------------------------------------------------------------------------- weather


def _weather(ctx: ToolContext, location: str = "", latitude: float | None = None, longitude: float | None = None, **_: Any) -> str:
    try:
        with httpx.Client(timeout=ctx.http_timeout) as client:
            if latitude is None or longitude is None:
                if not location:
                    return "ERROR: provide a location name or latitude/longitude."
                geo = client.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": location, "count": 1},
                )
                geo.raise_for_status()
                results = geo.json().get("results") or []
                if not results:
                    return f"ERROR: location {location!r} not found."
                latitude, longitude = results[0]["latitude"], results[0]["longitude"]
                location = f"{results[0].get('name')}, {results[0].get('country', '')}".strip(", ")
            resp = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={"latitude": latitude, "longitude": longitude, "current": "temperature_2m,wind_speed_10m,weather_code"},
            )
            resp.raise_for_status()
            current = resp.json().get("current", {})
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return f"ERROR: weather lookup failed: {exc}"
    return (
        f"Current weather at {location or (latitude, longitude)}: {current.get('temperature_2m')} C, "
        f"wind {current.get('wind_speed_10m')} km/h, WMO code {current.get('weather_code')}."
    )


def _current_date(ctx: ToolContext, **_: Any) -> str:
    today = date.today()
    return f"Today is {today.isoformat()} ({today.strftime('%A')})."


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search the attached CSV table(s) for rows matching keywords (IDs, names, categories).",
        when_to_use="The brief involves catalogue/inventory/tabular lookups (SKUs, part numbers, price lists).",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords or an ID to search for, e.g. 'SP-1001' or 'purifier'."},
                "column": {"type": "string", "description": "Optional column name to restrict the search."},
            },
            "required": ["query"],
        },
        execute=_csv_lookup,
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate an arithmetic expression exactly, e.g. '3 * 420.00 + 95.5'.",
        when_to_use="The brief asks for totals, quantity x price, percentages or other numeric computation.",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "Arithmetic expression using + - * / ( ) %."}},
            "required": ["expression"],
        },
        execute=_calculator,
    ),
    "weather": ToolSpec(
        name="weather",
        description="Current weather for a place via the keyless Open-Meteo API.",
        when_to_use="The brief explicitly needs live weather / sea or port conditions.",
        parameters={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or port name."},
                "latitude": {"type": "number"},
                "longitude": {"type": "number"},
            },
        },
        execute=_weather,
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Return today's date.",
        when_to_use="The brief needs reasoning relative to today (deadlines, validity windows, notice periods).",
        parameters={"type": "object", "properties": {}},
        execute=_current_date,
    ),
}


def list_tools() -> list[dict[str, str]]:
    return [{"name": t.name, "description": t.description, "when_to_use": t.when_to_use} for t in TOOL_REGISTRY.values()]


def get_tool(name: str) -> ToolSpec:
    if name not in TOOL_REGISTRY:
        raise KeyError(f"Unknown tool {name!r}. Available: {sorted(TOOL_REGISTRY)}")
    return TOOL_REGISTRY[name]


def run_tool(name: str, ctx: ToolContext, arguments: dict[str, Any] | None = None) -> str:
    spec = get_tool(name)
    try:
        return spec.execute(ctx, **(arguments or {}))
    except TypeError as exc:
        return f"ERROR: bad arguments for {name}: {exc}"
