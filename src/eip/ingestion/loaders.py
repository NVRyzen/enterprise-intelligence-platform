"""Convert uploaded bytes into plain text (markdown headings preserved where possible)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import PurePath

SUPPORTED = {".txt", ".md", ".markdown", ".pdf", ".html", ".htm", ".json", ".csv"}


class UnsupportedFileType(ValueError):
    pass


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## Page {i}\n\n{text}")
    return "\n\n".join(pages)


def _html(data: bytes) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()
    lines: list[str] = []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "pre"]):
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            lines.append(f"{'#' * int(el.name[1])} {text}")
        else:
            lines.append(text)
    return "\n\n".join(lines)


def _csv(data: bytes) -> str:
    rows = list(csv.reader(io.StringIO(data.decode("utf-8", errors="replace"))))
    if not rows:
        return ""
    header, body = rows[0], rows[1:]
    return "\n".join("; ".join(f"{h}: {v}" for h, v in zip(header, r, strict=False)) for r in body)


def load_text(filename: str, data: bytes) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise UnsupportedFileType(f"Unsupported file type: {ext or 'unknown'}")
    if ext == ".pdf":
        return _pdf(data)
    if ext in (".html", ".htm"):
        return _html(data)
    if ext == ".csv":
        return _csv(data)
    if ext == ".json":
        return json.dumps(json.loads(data), indent=2, ensure_ascii=False)
    return data.decode("utf-8", errors="replace")


def mime_for(filename: str) -> str:
    return {
        ".pdf": "application/pdf",
        ".html": "text/html",
        ".htm": "text/html",
        ".md": "text/markdown",
        ".markdown": "text/markdown",
        ".json": "application/json",
        ".csv": "text/csv",
    }.get(PurePath(filename).suffix.lower(), "text/plain")
