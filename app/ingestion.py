"""Markdown document ingestion, versioning, and section-based chunking."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml


@dataclass(frozen=True)
class DocumentMeta:
    """Front-matter metadata for a canonical active document."""

    doc_id: str
    title: str
    team: str
    date: str
    version: str
    status: str
    source_path: str


@dataclass(frozen=True)
class DocumentChunk:
    """A single indexed chunk with section and version metadata."""

    chunk_id: str
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    chapter: str
    section: str
    section_slug: str
    text: str
    raw_text: str


@dataclass(frozen=True)
class ParsedCorpus:
    """In-memory representation of active documents, chunks, and section index."""

    documents: dict[str, DocumentMeta]
    chunks: list[DocumentChunk]
    sections: dict[tuple[str, str], DocumentChunk]


def slugify(text: str) -> str:
    """Normalize a heading or section identifier into a URL-safe slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned


def _parse_version(version_str: str) -> tuple[int, ...]:
    """Parse semantic/numeric version strings like '2.0' into comparable tuples."""
    parts = re.findall(r"\d+", str(version_str))
    return tuple(int(p) for p in parts) if parts else (0,)


def _split_front_matter(content: str) -> tuple[dict[str, object], str]:
    """Extract YAML front matter and remaining Markdown body."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", content, flags=re.DOTALL)
    if not match:
        return {}, content
    meta = yaml.safe_load(match.group(1)) or {}
    return meta, match.group(2)


def _chunk_markdown_body(
    meta: DocumentMeta,
    body: str,
    chunk_mode: Literal["subsection", "chapter"],
) -> list[DocumentChunk]:
    """Split a Markdown body into chapter (##) or subsection (###) chunks."""
    chunks: list[DocumentChunk] = []
    lines = body.splitlines()

    current_chapter = meta.title
    current_section = meta.title
    buffer: list[str] = []
    idx = 0

    def flush() -> None:
        nonlocal idx
        raw = "\n".join(buffer).strip()
        if not raw:
            return
        idx += 1
        sec_label = (
            f"{current_chapter} > {current_section}"
            if current_section != current_chapter
            else current_chapter
        )
        contextualized = f"[Document: {meta.title} | Section: {sec_label}]\n{raw}"
        chunk_id = f"{meta.doc_id}::{slugify(current_section)}::{idx}"
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                doc_id=meta.doc_id,
                title=meta.title,
                team=meta.team,
                date=meta.date,
                version=meta.version,
                chapter=current_chapter,
                section=current_section,
                section_slug=slugify(current_section),
                text=contextualized,
                raw_text=raw,
            )
        )

    for line in lines:
        if line.startswith("# ") and not line.startswith("## "):
            # Top-level document title; skip duplicating as a chunk header
            continue
        if line.startswith("## "):
            flush()
            buffer = []
            current_chapter = line[3:].strip()
            current_section = current_chapter
            continue
        if line.startswith("### ") and chunk_mode == "subsection":
            flush()
            buffer = []
            current_section = line[4:].strip()
            continue
        buffer.append(line)

    flush()
    return chunks


def load_corpus(
    docs_dir: str,
    chunk_mode: Literal["subsection", "chapter"] = "subsection",
) -> ParsedCorpus:
    """Load, version-filter, and chunk all active Markdown documents in docs_dir."""
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    candidates: dict[str, list[tuple[DocumentMeta, str]]] = {}
    for md_file in sorted(root.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        fm, body = _split_front_matter(raw)
        if not fm or "doc_id" not in fm:
            continue
        status = str(fm.get("status", "current")).lower()
        if status == "superseded":
            continue

        meta = DocumentMeta(
            doc_id=str(fm["doc_id"]),
            title=str(fm.get("title", md_file.stem)),
            team=str(fm.get("team", "all")).lower(),
            date=str(fm.get("date", "")),
            version=str(fm.get("version", "1.0")),
            status=status,
            source_path=str(md_file),
        )
        candidates.setdefault(meta.doc_id, []).append((meta, body))

    active_docs: dict[str, DocumentMeta] = {}
    all_chunks: list[DocumentChunk] = []
    section_index: dict[tuple[str, str], DocumentChunk] = {}

    for doc_id, entries in candidates.items():
        # Pick highest version, breaking ties by date
        entries.sort(key=lambda item: (_parse_version(item[0].version), item[0].date), reverse=True)
        meta, body = entries[0]
        active_docs[doc_id] = meta

        doc_chunks = _chunk_markdown_body(meta, body, chunk_mode=chunk_mode)
        all_chunks.extend(doc_chunks)
        for chunk in doc_chunks:
            section_index[(doc_id, chunk.section_slug)] = chunk

    return ParsedCorpus(documents=active_docs, chunks=all_chunks, sections=section_index)
