"""Docling AST and Markdown document parser preserving headings, tables, and page numbers."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import pypdfium2 as pdfium  # type: ignore[import-untyped]
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from pydantic import BaseModel

from compliance_copilot.domain.models import Authority

_PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->")
_PAGE_BREAK_RE = re.compile(r"<!--\s*page_break\s*-->")
_SECTION_MARKER_RE = re.compile(r"<!--\s*section:\s*([^\s>]+)\s*-->")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_CANONICAL_PREFIX_RE = re.compile(
    r"^(5-2\.[A-Z]\.\d+|GEP-\d+-Sec-\d+|GAC-ITEM-\d+|GAC-GEP-\d+|GAC-ECH|"
    r"CUSMA-\d+[A-Z]?|D\d+-\d+-\d+)\b"
)


class ParsedSection(BaseModel):
    section_id: str
    heading_path: list[str]
    page_start: int
    page_end: int
    markdown: str


class ParsedDocument(BaseModel):
    doc_id: str
    authority: Authority
    sha256: str
    title: str = ""
    sections: list[ParsedSection]


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-")
    return cleaned or "section"


def _infer_section_id(
    doc_id: str,
    heading_text: str,
    pending_section_id: str | None,
    sec_counter: int,
) -> str:
    if pending_section_id:
        return pending_section_id
    match = _CANONICAL_PREFIX_RE.match(heading_text.strip())
    if match:
        return match.group(1)
    if sec_counter == 1:
        return doc_id
    return f"{doc_id}-{_slugify(heading_text)[:40]}"


class DoclingParser:
    """Converts MD/TXT/HTML/DOCX/PDF bytes into structured ParsedDocument sections."""

    def __init__(self, converter: DocumentConverter | None = None) -> None:
        self._converter = converter

    def _get_converter(self) -> DocumentConverter:
        if self._converter is None:
            pdf_opts = PdfPipelineOptions(
                do_ocr=False,
                do_table_structure=False,
                enable_remote_services=False,
            )
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)}
            )
        return self._converter

    def _pdfium_fallback_markdown(self, raw: bytes) -> str:
        pdf_doc = pdfium.PdfDocument(raw)
        pages_md: list[str] = []
        try:
            for idx, page in enumerate(pdf_doc, start=1):
                textpage = page.get_textpage()
                text = textpage.get_text_bounded().strip()
                pages_md.append(f"<!-- page: {idx} -->\n{text}")
        finally:
            pdf_doc.close()
        return "\n\n".join(pages_md)

    def _convert_to_markdown(self, filename: str, raw: bytes) -> str:
        suffix = Path(filename).suffix.lower()
        if suffix in {".md", ".txt", ""}:
            return raw.decode("utf-8", errors="replace")

        custom_converter_supplied = self._converter is not None
        stream = DocumentStream(name=filename, stream=io.BytesIO(raw))
        try:
            converter = self._get_converter()
            result = converter.convert(stream)
            return str(
                result.document.export_to_markdown(page_break_placeholder="<!-- page_break -->")
            )
        except Exception:
            if suffix == ".pdf" and not custom_converter_supplied:
                return self._pdfium_fallback_markdown(raw)
            raise

    def _split_markdown_sections(
        self,
        doc_id: str,
        title: str,
        markdown: str,
    ) -> list[ParsedSection]:
        lines = markdown.splitlines()
        sections: list[ParsedSection] = []
        heading_stack: list[tuple[int, str]] = []

        current_page = 1
        pending_section_id: str | None = None

        active_section_id: str | None = None
        active_heading_path: list[str] = []
        active_page_start = 1
        active_page_end = 1
        active_lines: list[str] = []
        sec_counter = 0

        def flush_active() -> None:
            if active_section_id is None:
                return
            body = "\n".join(active_lines).strip()
            if not body:
                return
            sections.append(
                ParsedSection(
                    section_id=active_section_id,
                    heading_path=list(active_heading_path) or [title or doc_id],
                    page_start=active_page_start,
                    page_end=max(active_page_start, active_page_end),
                    markdown=body,
                )
            )

        for line in lines:
            page_match = _PAGE_MARKER_RE.search(line)
            if page_match:
                current_page = int(page_match.group(1))
                if active_section_id is not None and active_lines:
                    active_page_end = max(active_page_end, current_page)
                elif active_section_id is not None and not active_lines:
                    active_page_start = current_page
                    active_page_end = current_page
                continue

            if _PAGE_BREAK_RE.search(line):
                current_page += 1
                if active_section_id is not None:
                    active_page_end = max(active_page_end, current_page)
                continue

            sec_match = _SECTION_MARKER_RE.search(line)
            if sec_match:
                pending_section_id = sec_match.group(1).strip()
                continue

            heading_match = _HEADING_RE.match(line)
            if heading_match:
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()

                flush_active()

                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_text))

                sec_counter += 1
                active_section_id = _infer_section_id(
                    doc_id=doc_id,
                    heading_text=heading_text,
                    pending_section_id=pending_section_id,
                    sec_counter=sec_counter,
                )
                pending_section_id = None
                active_heading_path = [h for _, h in heading_stack]
                active_page_start = current_page
                active_page_end = current_page
                active_lines = []
                continue

            if active_section_id is None:
                stripped = line.strip()
                if not stripped:
                    continue
                sec_counter += 1
                active_section_id = pending_section_id or doc_id
                pending_section_id = None
                active_heading_path = [h for _, h in heading_stack] or [title or doc_id]
                active_page_start = current_page
                active_page_end = current_page
                active_lines = [line]
            else:
                if not active_lines and not line.strip():
                    continue
                active_lines.append(line)
                active_page_end = max(active_page_end, current_page)

        flush_active()

        if not sections:
            cleaned = _PAGE_BREAK_RE.sub("", _PAGE_MARKER_RE.sub("", markdown)).strip()
            if cleaned:
                sections.append(
                    ParsedSection(
                        section_id=doc_id,
                        heading_path=[title or doc_id],
                        page_start=1,
                        page_end=max(1, current_page),
                        markdown=cleaned,
                    )
                )

        return sections

    def parse_bytes(
        self,
        doc_id: str,
        authority: Authority,
        filename: str,
        raw: bytes,
        title: str = "",
    ) -> ParsedDocument:
        """Parse raw document bytes into a ParsedDocument with hierarchical sections."""
        sha256 = hashlib.sha256(raw).hexdigest()
        markdown = self._convert_to_markdown(filename=filename, raw=raw)
        sections = self._split_markdown_sections(doc_id=doc_id, title=title, markdown=markdown)
        return ParsedDocument(
            doc_id=doc_id,
            authority=authority,
            sha256=sha256,
            title=title,
            sections=sections,
        )
