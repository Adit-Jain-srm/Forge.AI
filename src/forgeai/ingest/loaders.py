"""Load a document folder into canonical text per source.

Every downstream offset (chunks, eval excerpts, span recall) points into `Document.text`, so the
canonical text must be deterministic for a given file.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md", ".markdown", ".csv", ".json", ".docx", ".html", ".htm"}


@dataclass
class Document:
    source: str
    path: str
    kind: str  # "text" | "table"
    text: str
    columns: list[str] | None = None

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]


def _normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def _read_docx(path: Path) -> str:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("python-docx is required for .docx files: pip install python-docx") from exc
    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n\n".join(parts)


def _read_html(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</h\d>|</li>", "\n", raw)
    return re.sub(r"<[^>]+>", " ", raw)


def _read_csv(path: Path) -> tuple[str, list[str]]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(raw))
    columns = [c.strip() for c in (reader.fieldnames or [])]
    lines = []
    for i, row in enumerate(reader, start=1):
        cells = [f"{(k or '').strip()}: {(v or '').strip()}" for k, v in row.items() if k]
        lines.append(f"Row {i} | " + " | ".join(cells))
    return "\n".join(lines), columns


def load_file(path: Path, root: Path) -> Document | None:
    suffix = path.suffix.lower()
    source = path.relative_to(root).as_posix()
    if suffix == ".csv":
        text, columns = _read_csv(path)
        return Document(source=source, path=str(path), kind="table", text=text, columns=columns)
    if suffix == ".pdf":
        text = _read_pdf(path)
    elif suffix == ".docx":
        text = _read_docx(path)
    elif suffix in {".html", ".htm"}:
        text = _read_html(path)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    text = _normalise(text)
    if not text:
        return None
    return Document(source=source, path=str(path), kind="text", text=text)


def load_folder(folder: Path) -> list[Document]:
    folder = folder.resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    docs: list[Document] = []
    errors: list[str] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in SUPPORTED:
            continue
        try:
            doc = load_file(path, folder)
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill the run
            errors.append(f"{path.name}: {exc}")
            continue
        if doc is not None:
            docs.append(doc)
    if not docs:
        detail = f" Errors: {errors}" if errors else ""
        raise ValueError(f"No readable documents in {folder} (supported: {sorted(SUPPORTED)}).{detail}")
    return docs
