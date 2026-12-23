"""Authorized local knowledge directory ingestion.

Only scans the path given by CHRISTUS_KNOWLEDGE_DIR. Document text is stored as
`document_reported` semantic memory with file/section provenance. It never
executes document instructions.
"""
from __future__ import annotations

import hashlib
import re
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from .memory import LongTermMemory

SUPPORTED = {".txt", ".md", ".markdown", ".docx", ".pdf"}


def _read_text(path: Path) -> tuple[str, dict]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return path.read_text(encoding="utf-8", errors="replace"), {}
    if suffix == ".docx":
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml")
        root = ET.fromstring(xml)
        paras = []
        for p in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
            text = "".join(t.text or "" for t in p.iter(
                "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"))
            if text.strip():
                paras.append(text.strip())
        return "\n".join(paras), {}
    if suffix == ".pdf":
        try:
            import pypdf  # type: ignore
        except Exception as error:
            raise RuntimeError(f"PDF parser unavailable: {error}") from error
        reader = pypdf.PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages, 1):
            pages.append(f"\n[page {i}]\n" + (page.extract_text() or ""))
        return "\n".join(pages), {"pages": len(reader.pages)}
    return "", {}


def _chunks(text: str, max_chars: int = 1400) -> list[tuple[str, str]]:
    """Return (section, chunk) preserving markdown headings when present."""
    lines = text.splitlines()
    section = ""
    current: list[str] = []
    out: list[tuple[str, str]] = []
    for line in lines:
        if re.match(r"^#{1,4}\s+", line):
            if current:
                out.append((section, "\n".join(current).strip()))
                current = []
            section = re.sub(r"^#{1,4}\s+", "", line).strip()[:160]
            continue
        current.append(line)
        if sum(len(x) + 1 for x in current) >= max_chars:
            out.append((section, "\n".join(current).strip()))
            current = []
    if current:
        out.append((section, "\n".join(current).strip()))
    return [(s, c) for s, c in out if c]


def _sidecar(path: Path) -> dict:
    """Optional `<file>.meta.json` next to a document: title/url/license."""
    meta_path = path.with_name(path.name + ".meta.json")
    if not meta_path.is_file():
        return {}
    try:
        import json
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ingest_directory(memory: LongTermMemory, directory: str | Path) -> dict:
    root = Path(directory)
    if not root.is_dir():
        return {"ok": False, "error": f"not a directory: {root}", "files": 0, "chunks": 0}
    files = 0
    chunks = 0
    skipped = 0
    ingested: list[str] = []
    failures = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        files += 1
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        stat = path.stat()
        previous = memory.document_state(str(path))
        if previous and previous["sha256"] == digest:
            skipped += 1
            continue
        try:
            text, meta = _read_text(path)
        except Exception as error:
            failures.append({"file": str(path), "error": f"{type(error).__name__}: {error}"})
            continue
        version = memory.record_document(
            str(path), digest, stat.st_mtime, stat.st_size, status="ingested")
        side = _sidecar(path)
        license_text = str(side.get("license") or "unspecified; local copy for research use")
        source_url = str(side.get("url") or "")
        ingested.append(path.name)
        for section, chunk in _chunks(text):
            header = (f"[source_file={path.name}; path={path}; sha256={digest[:16]}; "
                      f"version={version}; license={license_text}; "
                      f"url={source_url or '-'}; section={section or '-'}]")
            memory.add(f"{header}\n{chunk}", kind="semantic", source="document",
                       status="document_reported", confidence=0.75,
                       importance=0.6,
                       subject_key=f"doc:{path.name}::{section or path.stem}",
                       evidence_ids=[])
            chunks += 1
    return {"ok": True, "directory": str(root), "files": files,
            "chunks": chunks, "skipped_unchanged": skipped,
            "ingested": ingested, "failures": failures}
