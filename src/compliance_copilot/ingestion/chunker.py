"""Offline hierarchical chunker preserving Markdown tables and adjacent Note blocks."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from compliance_copilot.domain.models import Authority
from compliance_copilot.ingestion.parser import ParsedDocument

_DEFAULT_TOKENIZER_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "tokenizer" / "tokenizer.json"
)
_CHUNK_NAMESPACE = uuid.UUID("7f3b9c8e-2a41-4c9d-9e77-4f88c210e501")
_NOTE_BLOCK_RE = re.compile(r"^Note\s+\d+\s*:", re.IGNORECASE)


class ParentSectionRecord(BaseModel):
    parent_id: str
    doc_id: str
    authority: Authority
    section_id: str
    heading_path: list[str]
    page_start: int
    page_end: int
    markdown_text: str


class RegulatoryChunk(BaseModel):
    chunk_id: str
    doc_id: str
    authority: Authority
    section_id: str
    heading_path: list[str]
    page_start: int
    page_end: int
    chunk_index: int
    raw_text: str
    contextual_text: str
    token_count: int


class ChunkingOutput(BaseModel):
    parents: list[ParentSectionRecord]
    chunks: list[RegulatoryChunk]


@dataclass(frozen=True)
class _LogicalUnit:
    text: str
    is_table_or_protected: bool
    tokens: int


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and "|" in stripped[1:]


class HierarchicalChunker:
    """Structure-aware chunker backed strictly by a bundled offline tokenizers.Tokenizer."""

    def __init__(
        self,
        max_tokens: int = 384,
        overlap_tokens: int = 48,
        tokenizer_path: Path | None = None,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if overlap_tokens < 0:
            raise ValueError("overlap_tokens must be non-negative")
        self._max_tokens = max_tokens
        self._overlap_tokens = min(overlap_tokens, max(0, max_tokens // 2))
        resolved = tokenizer_path or _DEFAULT_TOKENIZER_PATH
        if not resolved.is_file():
            raise FileNotFoundError(f"Offline tokenizer asset not found at {resolved}")
        self._tokenizer = Tokenizer.from_file(str(resolved))

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tokenizer.encode(text).ids)

    def _split_into_logical_units(self, markdown: str) -> list[_LogicalUnit]:
        """Group lines into paragraph/table units and keep adjacent Note blocks attached."""
        lines = markdown.splitlines()
        raw_blocks: list[tuple[str, bool]] = []
        prose_buf: list[str] = []
        table_buf: list[str] = []

        def flush_prose() -> None:
            if prose_buf:
                text = "\n".join(prose_buf).strip()
                if text:
                    raw_blocks.append((text, False))
                prose_buf.clear()

        def flush_table() -> None:
            if table_buf:
                text = "\n".join(table_buf).strip()
                if text:
                    raw_blocks.append((text, True))
                table_buf.clear()

        for line in lines:
            if _is_table_line(line):
                flush_prose()
                table_buf.append(line)
            elif not line.strip():
                flush_table()
                flush_prose()
            else:
                flush_table()
                prose_buf.append(line)

        flush_table()
        flush_prose()

        # Keep immediately adjacent "Note N:" exclusion blocks attached to preceding table/clause
        merged: list[tuple[str, bool]] = []
        for text, is_table in raw_blocks:
            if merged and _NOTE_BLOCK_RE.match(text):
                prev_text, prev_protected = merged[-1]
                combined = f"{prev_text}\n\n{text}"
                if self.count_tokens(combined) <= self._max_tokens * 2:
                    merged[-1] = (combined, prev_protected or is_table)
                    continue
            merged.append((text, is_table))

        units: list[_LogicalUnit] = []
        for text, is_protected in merged:
            tok_count = self.count_tokens(text)
            if tok_count <= self._max_tokens or (
                is_protected and tok_count <= self._max_tokens * 2
            ):
                units.append(
                    _LogicalUnit(
                        text=text,
                        is_table_or_protected=is_protected,
                        tokens=tok_count,
                    )
                )
            else:
                units.extend(self._split_oversized_unit(text, is_protected))

        return units

    def _split_oversized_unit(self, text: str, is_protected: bool) -> list[_LogicalUnit]:
        """Split a unit that exceeds max_tokens (or max_tokens * 2 for tables) by lines/words."""
        sub_parts: list[str] = []
        if is_protected:
            pieces = text.splitlines()
            sep = "\n"
        else:
            pieces = re.split(r"(?<=[.!?])\s+", text)
            sep = " "

        buf: list[str] = []
        for piece in pieces:
            candidate = sep.join([*buf, piece]).strip()
            if buf and self.count_tokens(candidate) > self._max_tokens:
                sub_parts.append(sep.join(buf).strip())
                buf = [piece]
            elif self.count_tokens(piece) > self._max_tokens:
                if buf:
                    sub_parts.append(sep.join(buf).strip())
                    buf = []
                # Fallback word split for extremely long single sentences
                words = piece.split()
                wbuf: list[str] = []
                for word in words:
                    wcand = " ".join([*wbuf, word])
                    if wbuf and self.count_tokens(wcand) > self._max_tokens:
                        sub_parts.append(" ".join(wbuf))
                        wbuf = [word]
                    else:
                        wbuf.append(word)
                if wbuf:
                    sub_parts.append(" ".join(wbuf))
            else:
                buf.append(piece)
        if buf:
            sub_parts.append(sep.join(buf).strip())

        return [
            _LogicalUnit(text=part, is_table_or_protected=False, tokens=self.count_tokens(part))
            for part in sub_parts
            if part
        ]

    def _trailing_overlap(self, text: str) -> str:
        if self._overlap_tokens <= 0 or not text:
            return ""
        words = text.split()
        if not words:
            return ""
        kept: list[str] = []
        for word in reversed(words):
            cand = " ".join([word, *kept])
            if self.count_tokens(cand) > self._overlap_tokens:
                break
            kept.insert(0, word)
        return " ".join(kept)

    def chunk(self, doc: ParsedDocument) -> ChunkingOutput:
        """Split a ParsedDocument into ParentSectionRecords and contextualized RegulatoryChunks."""
        parents: list[ParentSectionRecord] = []
        chunks: list[RegulatoryChunk] = []

        for section in doc.sections:
            parent_id = f"{doc.doc_id}::{section.section_id}"
            parents.append(
                ParentSectionRecord(
                    parent_id=parent_id,
                    doc_id=doc.doc_id,
                    authority=doc.authority,
                    section_id=section.section_id,
                    heading_path=section.heading_path,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    markdown_text=section.markdown,
                )
            )

            units = self._split_into_logical_units(section.markdown)
            if not units:
                continue

            heading_str = " > ".join(section.heading_path) if section.heading_path else doc.doc_id
            prefix = (
                f"[{doc.authority.value} | {doc.doc_id} | "
                f"{heading_str} | p.{section.page_start}]"
            )

            raw_segments: list[str] = []
            current_units: list[_LogicalUnit] = []
            overlap_prefix = ""

            for unit in units:
                if not current_units:
                    cand_parts = [overlap_prefix, unit.text] if overlap_prefix else [unit.text]
                    cand_text = "\n\n".join(cand_parts)
                    if overlap_prefix and self.count_tokens(cand_text) > self._max_tokens:
                        # Drop overlap if the standalone unit (e.g., table+Note) fits better alone
                        overlap_prefix = ""
                    current_units.append(unit)
                    continue

                prev_parts = [overlap_prefix] if overlap_prefix else []
                prev_text = "\n\n".join([*prev_parts, *(u.text for u in current_units)])
                cand_text = f"{prev_text}\n\n{unit.text}"

                if self.count_tokens(cand_text) <= self._max_tokens:
                    current_units.append(unit)
                else:
                    raw_segments.append(prev_text)
                    last_unit = current_units[-1]
                    overlap_prefix = (
                        "" if last_unit.is_table_or_protected else self._trailing_overlap(prev_text)
                    )
                    current_units = [unit]

            if current_units:
                prev_parts = [overlap_prefix] if overlap_prefix else []
                final_text = "\n\n".join([*prev_parts, *(u.text for u in current_units)])
                raw_segments.append(final_text)

            for chunk_index, raw_text in enumerate(raw_segments):
                contextual_text = f"{prefix}\n{raw_text}"
                chunk_key = f"{doc.doc_id}:{section.section_id}:{chunk_index}:{raw_text}"
                chunk_id = str(uuid.uuid5(_CHUNK_NAMESPACE, chunk_key))
                chunks.append(
                    RegulatoryChunk(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        authority=doc.authority,
                        section_id=section.section_id,
                        heading_path=section.heading_path,
                        page_start=section.page_start,
                        page_end=section.page_end,
                        chunk_index=chunk_index,
                        raw_text=raw_text,
                        contextual_text=contextual_text,
                        token_count=self.count_tokens(contextual_text),
                    )
                )

        return ChunkingOutput(parents=parents, chunks=chunks)
