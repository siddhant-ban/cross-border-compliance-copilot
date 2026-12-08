"""Cross-reference extractor building deterministic regulatory citation graph edges."""

from __future__ import annotations

import re

from pydantic import BaseModel

from compliance_copilot.ingestion.chunker import ParentSectionRecord

_XREF_PATTERN = re.compile(
    r"\b("
    r"Note\s+\d+"
    r"|Annex\s+\d+-[A-Z]"
    r"|GEP-\d+"
    r"|D\d+-\d+-\d+"
    r"|Section\s+\d+(?:\.\d+)*"
    r"|Item\s+5\d{3}"
    r")\b"
)


class CitationEdgeRecord(BaseModel):
    source_doc_id: str
    source_section_id: str
    target_ref: str
    target_doc_id: str | None = None
    target_section_id: str | None = None
    edge_type: str = "cross_reference"


def extract_cross_references(section: ParentSectionRecord) -> list[CitationEdgeRecord]:
    """Extract deduplicated cross-references from a ParentSectionRecord's markdown text."""
    seen: set[str] = set()
    edges: list[CitationEdgeRecord] = []

    for match in _XREF_PATTERN.finditer(section.markdown_text):
        normalized = re.sub(r"\s+", " ", match.group(1).strip())
        if normalized == section.section_id:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        edges.append(
            CitationEdgeRecord(
                source_doc_id=section.doc_id,
                source_section_id=section.section_id,
                target_ref=normalized,
                edge_type="cross_reference",
            )
        )

    return edges
