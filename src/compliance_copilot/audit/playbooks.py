"""Versioned YAML compliance playbook loader and obligation selector."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from compliance_copilot.audit.schemas import ExtractedDealPacket, PlaybookObligation
from compliance_copilot.domain.models import Authority

_DEFAULT_PLAYBOOKS_DIR = Path(__file__).resolve().parent.parent / "playbooks"


class _ApplicabilityRule(BaseModel):
    directions: list[Literal["import", "export"]] | None = None
    product_kinds: list[Literal["hardware", "software", "hybrid"]] | None = None
    cusma_claimed: bool | None = None
    is_us_origin_item: bool | None = None
    require_contract: bool = False
    require_bom_or_hardware: bool = False


class _YamlObligationEntry(BaseModel):
    obligation_id: str
    authority: Authority
    title: str
    severity: Literal["critical", "high", "medium", "low"] = "high"
    query_hint: str
    deterministic_rule_ids: list[str] = Field(default_factory=list)
    requires_llm_adjudication: bool = False
    when: _ApplicabilityRule = Field(default_factory=_ApplicabilityRule)

    def to_obligation(self) -> PlaybookObligation:
        return PlaybookObligation(
            obligation_id=self.obligation_id,
            authority=self.authority,
            title=self.title,
            severity=self.severity,
            query_hint=self.query_hint,
            deterministic_rule_ids=list(self.deterministic_rule_ids),
            requires_llm_adjudication=self.requires_llm_adjudication,
        )

    def matches(self, packet: ExtractedDealPacket) -> bool:
        tx = packet.transaction
        cond = self.when
        if cond.directions is not None and tx.direction not in cond.directions:
            return False
        if cond.product_kinds is not None and tx.product_kind not in cond.product_kinds:
            return False
        if cond.cusma_claimed is not None and tx.cusma_claimed is not cond.cusma_claimed:
            return False
        if (
            cond.is_us_origin_item is not None
            and tx.is_us_origin_item is not cond.is_us_origin_item
        ):
            return False
        if cond.require_contract and packet.contract is None:
            return False
        return not (
            cond.require_bom_or_hardware
            and packet.bom is None
            and tx.product_kind not in {"hardware", "hybrid"}
        )


class _YamlPlaybookFile(BaseModel):
    version: str
    authority: Authority
    playbook_id: str
    title: str
    obligations: list[_YamlObligationEntry]


class PlaybookRegistry:
    """Loads versioned YAML compliance playbooks and selects applicable obligations."""

    def __init__(
        self,
        playbook_dir: Path | None = None,
        version: str = "v1",
    ) -> None:
        self._playbook_dir = playbook_dir or _DEFAULT_PLAYBOOKS_DIR
        self._version = version
        self._entries: list[_YamlObligationEntry] = []
        self._by_id: dict[str, PlaybookObligation] = {}
        self._load()

    def _load(self) -> None:
        if not self._playbook_dir.exists():
            raise FileNotFoundError(f"Playbook directory not found: {self._playbook_dir}")

        pattern = f"*_{self._version}.yaml"
        files = sorted(self._playbook_dir.glob(pattern))
        if not files:
            raise FileNotFoundError(
                f"No playbook YAML files matching {pattern!r} in {self._playbook_dir}"
            )

        for path in files:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            parsed = _YamlPlaybookFile.model_validate(raw)
            if parsed.version != self._version:
                continue
            for entry in parsed.obligations:
                self._entries.append(entry)
                self._by_id[entry.obligation_id] = entry.to_obligation()

    @property
    def version(self) -> str:
        return self._version

    def all_obligations(self) -> list[PlaybookObligation]:
        """Return all loaded obligations for the active playbook version."""
        return [entry.to_obligation() for entry in self._entries]

    def get_obligation(self, obligation_id: str) -> PlaybookObligation | None:
        """Look up a single obligation by ID."""
        return self._by_id.get(obligation_id)

    def select_checks(self, packet: ExtractedDealPacket) -> list[PlaybookObligation]:
        """Select applicable obligations for the given transaction and extracted deal packet."""
        return [entry.to_obligation() for entry in self._entries if entry.matches(packet)]
