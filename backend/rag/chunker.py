"""Structure-aware Markdown chunker preserving header hierarchy and service metadata."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from backend.rag.schemas import DocumentChunk

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*\r?\n?", re.DOTALL)
_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def slugify_section(title: str) -> str:
    """Convert a section title into a stable URL-style anchor slug."""
    slug = _NON_ALNUM_RE.sub("-", title.lower()).strip("-")
    return slug or "overview"


def _parse_frontmatter(markdown_text: str) -> tuple[str | None, list[str], str]:
    """Extract optional YAML frontmatter (`title`, `services`) and remaining body."""
    match = _FRONTMATTER_RE.match(markdown_text)
    if match is None:
        return None, [], markdown_text

    raw_meta = yaml.safe_load(match.group(1))
    body = markdown_text[match.end() :]
    if not isinstance(raw_meta, dict):
        return None, [], body

    title_raw = raw_meta.get("title")
    title = str(title_raw).strip() if isinstance(title_raw, str) and title_raw.strip() else None

    services_raw = raw_meta.get("services")
    service_tags: list[str] = []
    if isinstance(services_raw, list):
        for item in services_raw:
            normalized = str(item).strip().lower()
            if normalized and normalized not in service_tags:
                service_tags.append(normalized)
    elif isinstance(services_raw, str) and services_raw.strip():
        service_tags.append(services_raw.strip().lower())

    return title, service_tags, body


def _estimate_token_count(text: str) -> int:
    """Estimate token count deterministically from whitespace-separated terms."""
    return max(len(text.split()), 1)


def _split_oversized_section(text: str, max_chars: int) -> list[str]:
    """Split an oversized section on paragraph boundaries without breaking code blocks."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    blocks: list[str] = []
    current_lines: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in cleaned.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match is not None:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""

        if not in_fence and not line.strip():
            if current_lines:
                blocks.append("\n".join(current_lines).strip())
                current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        blocks.append("\n".join(current_lines).strip())

    parts: list[str] = []
    buffer: list[str] = []
    buffer_len = 0

    for block in blocks:
        addition = len(block) + (2 if buffer else 0)
        if buffer and buffer_len + addition > max_chars:
            parts.append("\n\n".join(buffer))
            buffer = [block]
            buffer_len = len(block)
        else:
            buffer.append(block)
            buffer_len += addition

    if buffer:
        parts.append("\n\n".join(buffer))

    return [part for part in parts if part.strip()]


def chunk_markdown_text(
    markdown_text: str,
    *,
    source_file: str,
    max_chunk_chars: int = 1800,
    extra_service_tags: list[str] | None = None,
) -> list[DocumentChunk]:
    """Split a Markdown document into header-scoped `DocumentChunk` records."""
    if max_chunk_chars < 200:
        raise ValueError("max_chunk_chars must be at least 200")

    filename = Path(source_file).name
    if not filename:
        raise ValueError("source_file must not be empty")

    if not markdown_text.strip():
        return []

    doc_title, fm_services, body = _parse_frontmatter(markdown_text)
    service_tags = list(fm_services)
    if extra_service_tags:
        for tag in extra_service_tags:
            normalized = tag.strip().lower()
            if normalized and normalized not in service_tags:
                service_tags.append(normalized)

    sections: list[tuple[int, str, list[str]]] = []
    current_level = 0
    current_title = "Overview"
    current_lines: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in body.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match is not None:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""
            current_lines.append(line)
            continue

        if not in_fence:
            header_match = _HEADER_RE.match(line)
            if header_match is not None:
                body_text = "\n".join(current_lines).strip()
                if body_text:
                    sections.append((current_level, current_title, current_lines))
                level = len(header_match.group(1))
                title = header_match.group(2).strip()
                if level == 1 and doc_title is None:
                    doc_title = title
                current_level = level
                current_title = title
                current_lines = []
                continue

        current_lines.append(line)

    trailing_text = "\n".join(current_lines).strip()
    if trailing_text:
        sections.append((current_level, current_title, current_lines))

    chunks: list[DocumentChunk] = []
    effective_title = doc_title or Path(filename).stem.replace("_", " ").title()
    services_label = ", ".join(service_tags) if service_tags else "all"

    for section_level, section_title, lines in sections:
        raw_section_text = "\n".join(lines).strip()
        if not raw_section_text:
            continue

        anchor = slugify_section(section_title)
        sub_parts = _split_oversized_section(raw_section_text, max_chars=max_chunk_chars)
        for part_idx, part_text in enumerate(sub_parts):
            header_context = f"[{effective_title} | {section_title} | Services: {services_label}]"
            content = f"{header_context}\n{part_text}"
            chunk_id = f"{filename}::{anchor}::{part_idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    source_file=filename,
                    section_title=section_title,
                    section_anchor=anchor,
                    service_tags=service_tags,
                    content=content,
                    header_level=section_level,
                    token_count=_estimate_token_count(content),
                )
            )

    return chunks


def chunk_runbooks_dir(
    runbooks_dir: Path | str,
    *,
    max_chunk_chars: int = 1800,
) -> tuple[int, list[DocumentChunk]]:
    """Chunk all Markdown runbooks and postmortems in a directory deterministically."""
    directory = Path(runbooks_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Runbooks directory not found: {directory}")

    md_files = sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix == ".md"
    )
    all_chunks: list[DocumentChunk] = []
    doc_count = 0

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        doc_chunks = chunk_markdown_text(
            text,
            source_file=md_path.name,
            max_chunk_chars=max_chunk_chars,
        )
        if doc_chunks:
            doc_count += 1
            all_chunks.extend(doc_chunks)

    return doc_count, all_chunks
