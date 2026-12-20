import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?(.*)\Z", re.DOTALL)
_H2_HEADING_RE = re.compile(r"^##[ \t]+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class PolicyChunkData:
    """A single parsed policy section ready for embedding and persistence."""

    section_id: str
    heading: str
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ParsedPolicyDocument:
    """A parsed Markdown policy file with frontmatter metadata and section chunks."""

    doc_key: str
    version: str
    category: str
    effective_from: datetime
    effective_to: datetime | None
    source_uri: str
    chunks: list[PolicyChunkData]


def slugify_section_id(heading: str) -> str:
    """Normalize a Markdown ## heading into a deterministic snake_case section_id."""
    slug = re.sub(r"[^a-z0-9]+", "_", heading.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"Heading {heading!r} produced an empty section_id")
    return slug


def _parse_datetime(value: Any, *, field_name: str, allow_none: bool) -> datetime | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"Frontmatter field {field_name!r} cannot be null")
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"null", "none", "~"}:
            if allow_none:
                return None
            raise ValueError(f"Frontmatter field {field_name!r} cannot be empty")
        parsed = datetime.fromisoformat(stripped)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    raise ValueError(f"Unsupported datetime value for {field_name!r}: {value!r}")


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter metadata and Markdown body from a policy document."""
    match = _FRONTMATTER_RE.match(raw_text)
    if match is None:
        raise ValueError("Policy document must start with YAML frontmatter delimited by '---'")

    yaml_block, body = match.group(1), match.group(2)
    loaded = yaml.safe_load(yaml_block)
    if not isinstance(loaded, dict):
        raise ValueError("YAML frontmatter must parse to a mapping")

    required_keys = ("doc_key", "version", "category", "effective_from")
    missing = [key for key in required_keys if key not in loaded or loaded[key] is None]
    if missing:
        raise ValueError(f"Missing required frontmatter fields: {', '.join(missing)}")

    effective_from = _parse_datetime(
        loaded["effective_from"], field_name="effective_from", allow_none=False
    )
    effective_to = _parse_datetime(
        loaded.get("effective_to"), field_name="effective_to", allow_none=True
    )
    assert effective_from is not None
    if effective_to is not None and effective_to <= effective_from:
        raise ValueError("Frontmatter effective_to must be strictly after effective_from")

    metadata = {
        "doc_key": str(loaded["doc_key"]).strip(),
        "version": str(loaded["version"]).strip(),
        "category": str(loaded["category"]).strip(),
        "effective_from": effective_from,
        "effective_to": effective_to,
    }
    for key in ("doc_key", "version", "category"):
        if not metadata[key]:
            raise ValueError(f"Frontmatter field {key!r} cannot be blank")

    return metadata, body


def chunk_markdown(
    body: str,
    *,
    doc_key: str,
    version: str,
    category: str,
) -> list[PolicyChunkData]:
    """Split a Markdown body into section chunks using level-2 (##) headings."""
    matches = list(_H2_HEADING_RE.finditer(body))
    if not matches:
        raise ValueError(f"Policy {doc_key}_{version} contains no '##' section headings")

    chunks: list[PolicyChunkData] = []
    seen_sections: set[str] = set()

    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        section_id = slugify_section_id(heading)
        if section_id in seen_sections:
            raise ValueError(
                f"Duplicate section_id {section_id!r} in policy {doc_key}_{version}"
            )
        seen_sections.add(section_id)

        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        section_body = body[start:end].strip()
        if not section_body:
            raise ValueError(
                f"Section {section_id!r} in policy {doc_key}_{version} has empty content"
            )

        content = f"## {heading}\n\n{section_body}"
        chunks.append(
            PolicyChunkData(
                section_id=section_id,
                heading=heading,
                content=content,
                metadata={
                    "doc_key": doc_key,
                    "version": version,
                    "category": category,
                    "heading": heading,
                    "section_id": section_id,
                },
            )
        )

    return chunks


def parse_policy_file(path: Path, *, base_dir: Path | None = None) -> ParsedPolicyDocument:
    """Read and parse a Markdown policy file into document metadata and ## section chunks."""
    raw_text = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw_text)
    chunks = chunk_markdown(
        body,
        doc_key=meta["doc_key"],
        version=meta["version"],
        category=meta["category"],
    )

    if base_dir is not None:
        try:
            source_uri = path.resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            source_uri = path.as_posix()
    else:
        source_uri = path.as_posix()

    return ParsedPolicyDocument(
        doc_key=meta["doc_key"],
        version=meta["version"],
        category=meta["category"],
        effective_from=meta["effective_from"],
        effective_to=meta["effective_to"],
        source_uri=source_uri,
        chunks=chunks,
    )
