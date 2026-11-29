"""Deterministic gate on tool attachment.

The LLM proposes tools; a tool survives only if the brief (or requirements scope) contains
evidence that it is needed, or the corpus structurally requires it (a CSV needs csv_lookup).
An HR agent that gets a weather tool is a factory defect, so the gate errs on the side of fewer tools.
"""

from __future__ import annotations

import re

from forgeai.tools.registry import TOOL_REGISTRY

TOOL_CUES: dict[str, tuple[str, ...]] = {
    "csv_lookup": (
        "csv", "catalogue", "catalog", "sku", "inventory", "spreadsheet", "table", "part number",
        "price list", "look up part", "lookup", "stock list",
    ),
    "calculator": (
        "calculat", "compute", "quantity", "unit price", "unit-price", "total cost", "totals", "multiply",
        "arithmetic", "sum of", "percentage", "price x", "×", "quantity×",
    ),
    "weather": ("weather", "meteo", "forecast", "wind", "sea state", "temperature outside"),
    "current_date": (
        "today", "current date", "deadline", "days until", "days left", "as of today", "expiry", "expires",
        "how long until", "due date",
    ),
}


def _negated(blob: str, cue: str) -> bool:
    for match in re.finditer(re.escape(cue), blob):
        window = blob[max(0, match.start() - 40) : match.start()]
        if re.search(r"\b(no|not|without|never|refuse|exclude|don't|do not)\b[^.]*$", window):
            return True
    return False


def select_tools(brief: str, scope: str = "", *, has_tables: bool = False) -> dict[str, str]:
    """Return {tool: rationale} for tools justified by the brief. LLM suggestions are not trusted."""
    blob = f"{brief}\n{scope}".lower()
    chosen: dict[str, str] = {}
    for name, cues in TOOL_CUES.items():
        if name not in TOOL_REGISTRY:
            continue
        matched = [c for c in cues if c in blob and not _negated(blob, c)]
        if matched:
            chosen[name] = f"brief mentions {matched[0]!r}"
    if has_tables and "csv_lookup" not in chosen and any(
        w in blob for w in ("look up", "lookup", "find part", "price", "catalog", "catalogue", "sku")
    ):
        chosen["csv_lookup"] = "corpus contains a table and the brief asks for lookups"
    return chosen
