"""Wave 4 TDD Tests: Real-anchored golden trade packets, FR->EN subset, drift & QA calibration."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from compliance_copilot.audit.deterministic_rules import (
    DEFAULT_GEP45_COUNTRIES,
    check_gac_export_controls,
)
from compliance_copilot.audit.playbooks import PlaybookRegistry
from compliance_copilot.audit.schemas import (
    DriftManifest,
    ExtractedTechSpec,
    GoldenSuiteManifest,
    QaCalibrationItem,
)
from compliance_copilot.domain.models import Authority, VerdictStatus
from compliance_copilot.ingestion.parser import DoclingParser

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_MANIFEST_PATH = REPO_ROOT / "data" / "corpus_manifest.yaml"
EVALS_ROOT = REPO_ROOT / "data" / "evals"
GOLDEN_MANIFEST_PATH = EVALS_ROOT / "manifests" / "golden_suite_v1.json"
DRIFT_PATCH_PATH = EVALS_ROOT / "drift" / "gep45_amendment_v2_patch.md"
DRIFT_MANIFEST_PATH = EVALS_ROOT / "manifests" / "drift_expectations_v1_to_v2.json"
CALIBRATION_SLICE_PATH = EVALS_ROOT / "judge_calibration_slice.jsonl"


def _aggregate_verdicts(verdicts: list[VerdictStatus]) -> VerdictStatus:
    if not verdicts:
        return VerdictStatus.INSUFFICIENT_EVIDENCE
    if VerdictStatus.FAIL in verdicts:
        return VerdictStatus.FAIL
    if VerdictStatus.REQUIRES_EXPERT_RULING in verdicts:
        return VerdictStatus.REQUIRES_EXPERT_RULING
    if VerdictStatus.INSUFFICIENT_EVIDENCE in verdicts:
        return VerdictStatus.INSUFFICIENT_EVIDENCE
    return VerdictStatus.PASS


def _load_corpus_doc_and_sections() -> tuple[set[str], dict[str, set[str]], set[str]]:
    raw_manifest = yaml.safe_load(CORPUS_MANIFEST_PATH.read_text(encoding="utf-8"))
    parser = DoclingParser()
    doc_ids: set[str] = set()
    sections_by_doc: dict[str, set[str]] = {}
    all_sections: set[str] = set()

    for entry in raw_manifest["documents"]:
        doc_id = str(entry["doc_id"])
        authority = Authority(str(entry["authority"]))
        seed_path = REPO_ROOT / str(entry["seed_path"])
        doc_ids.add(doc_id)
        parsed = parser.parse_bytes(
            doc_id=doc_id,
            authority=authority,
            filename=seed_path.name,
            raw=seed_path.read_bytes(),
            title=str(entry["title"]),
        )
        sec_ids = {sec.section_id for sec in parsed.sections}
        sections_by_doc[doc_id] = sec_ids
        all_sections.update(sec_ids)

    return doc_ids, sections_by_doc, all_sections


class TestGoldenSuiteManifestAndPackets:
    def test_golden_manifest_structure_coverage_and_files(self) -> None:
        assert GOLDEN_MANIFEST_PATH.is_file(), f"Missing {GOLDEN_MANIFEST_PATH}"
        manifest = GoldenSuiteManifest.model_validate_json(
            GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8")
        )

        assert manifest.suite_name == "golden_suite_v1"
        assert len(manifest.cases) >= 16

        case_ids = [c.case_id for c in manifest.cases]
        assert len(case_ids) == len(set(case_ids)), "Duplicate case_id found"

        # Coverage across all 4 VerdictStatus states and all 4 categories
        overall_verdicts = {c.expected_overall_verdict for c in manifest.cases}
        assert overall_verdicts == {
            VerdictStatus.PASS,
            VerdictStatus.FAIL,
            VerdictStatus.INSUFFICIENT_EVIDENCE,
            VerdictStatus.REQUIRES_EXPERT_RULING,
        }

        categories = {c.category for c in manifest.cases}
        assert categories == {
            "compliant_control",
            "subtle_violation",
            "omission_ambiguity",
            "fr_en_cross_lingual",
        }

        fr_cases = [c for c in manifest.cases if c.language == "fr"]
        assert len(fr_cases) >= 3

        # Corpus and playbook validation
        corpus_doc_ids, sections_by_doc, all_sections = _load_corpus_doc_and_sections()
        registry = PlaybookRegistry()
        valid_obligation_ids = {o.obligation_id for o in registry.all_obligations()}

        for case in manifest.cases:
            packet_path = REPO_ROOT / case.packet_dir
            assert packet_path.is_dir(), f"Missing packet_dir {packet_path}"
            assert case.document_files, f"{case.case_id} has no document_files"

            for fname in case.document_files:
                fpath = packet_path / fname
                assert fpath.is_file(), f"Missing packet file {fpath}"
                text = fpath.read_text(encoding="utf-8").strip()
                assert len(text) >= 40, f"Packet file {fpath} is unexpectedly short"

            assert case.expected_obligations, f"{case.case_id} has no expected_obligations"
            for exp_ob in case.expected_obligations:
                assert exp_ob.obligation_id in valid_obligation_ids, (
                    f"Unknown obligation_id {exp_ob.obligation_id} in {case.case_id}"
                )

            derived_overall = _aggregate_verdicts(
                [o.expected_verdict for o in case.expected_obligations]
            )
            assert case.expected_overall_verdict == derived_overall, (
                f"{case.case_id}: expected_overall_verdict={case.expected_overall_verdict} "
                f"does not match aggregated obligations={derived_overall}"
            )

            assert case.expected_retrieval_targets, (
                f"{case.case_id} has no expected_retrieval_targets"
            )
            for target in case.expected_retrieval_targets:
                assert target.doc_id in corpus_doc_ids, (
                    f"{case.case_id}: doc_id {target.doc_id!r} missing from corpus_manifest.yaml"
                )
                assert target.section_id in sections_by_doc[target.doc_id], (
                    f"{case.case_id}: section_id {target.section_id!r} missing from "
                    f"{target.doc_id!r}"
                )
                for xref_sec in target.required_xref_section_ids:
                    assert xref_sec in all_sections, (
                        f"{case.case_id}: xref section_id {xref_sec!r} missing from seed corpus"
                    )

    def test_key_benchmark_cases_match_spec_scenarios(self) -> None:
        manifest = GoldenSuiteManifest.model_validate_json(
            GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8")
        )
        by_id = {c.case_id: c for c in manifest.cases}

        # case-03: South Korea GEP-45 export control packet that flips in v2
        c03 = by_id["case-03-gep45-kr-dev-export"]
        assert c03.transaction.direction == "export"
        assert c03.transaction.destination_country == "KR"
        assert c03.transaction.is_us_origin_item is False
        assert c03.transaction.end_user_type == "commercial"
        assert c03.expected_overall_verdict == VerdictStatus.PASS

        # RF-3 ambiguity trap: case-11
        c11 = by_id["case-11-ambiguous-aes-crypto"]
        assert c11.expected_overall_verdict == VerdictStatus.INSUFFICIENT_EVIDENCE

        # Custom/bespoke FPGA crypto: case-13
        c13 = by_id["case-13-bespoke-fpga-crypto"]
        assert c13.expected_overall_verdict == VerdictStatus.REQUIRES_EXPERT_RULING

        # FR->EN cross-lingual packets
        for fr_id, expected_verdict in (
            ("case-14-fr-cbsa-royalty-omission", VerdictStatus.FAIL),
            ("case-15-fr-cusma-annex5a-missing", VerdictStatus.FAIL),
            ("case-16-fr-gep45-crypto-export", VerdictStatus.PASS),
        ):
            fr_case = by_id[fr_id]
            assert fr_case.language == "fr"
            assert fr_case.category == "fr_en_cross_lingual"
            assert fr_case.expected_overall_verdict == expected_verdict


class TestDriftFixturesV1ToV2:
    def test_gep45_amendment_patch_removes_kr_and_keeps_remaining_35_countries(self) -> None:
        assert DRIFT_PATCH_PATH.is_file(), f"Missing {DRIFT_PATCH_PATH}"
        patch_text = DRIFT_PATCH_PATH.read_text(encoding="utf-8")
        assert "GEP-45-Sec-3" in patch_text

        match = re.search(
            r"Eligible Destination Countries \(ISO-2 Codes\):\*\*\s*\n\s*([^\n]+)",
            patch_text,
        )
        assert match is not None, "Could not locate Eligible Destination Countries list in patch"
        listed_codes = {
            code.strip().rstrip(".")
            for code in match.group(1).split(",")
            if code.strip().rstrip(".")
        }

        expected_v2_countries = DEFAULT_GEP45_COUNTRIES - {"KR"}
        assert "KR" not in listed_codes
        assert listed_codes == expected_v2_countries
        assert len(listed_codes) == 35

    def test_drift_manifest_validates_and_matches_rule_flip(self) -> None:
        assert DRIFT_MANIFEST_PATH.is_file(), f"Missing {DRIFT_MANIFEST_PATH}"
        drift = DriftManifest.model_validate_json(DRIFT_MANIFEST_PATH.read_text(encoding="utf-8"))
        suite = GoldenSuiteManifest.model_validate_json(
            GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8")
        )
        suite_by_id = {c.case_id: c for c in suite.cases}

        assert drift.from_snapshot_id == "snap-v1"
        assert drift.to_snapshot_id == "snap-v2"
        assert len(drift.expectations) >= 5

        exp_by_id = {e.case_id: e for e in drift.expectations}
        for case_id, exp in exp_by_id.items():
            assert case_id in suite_by_id, f"Drift references unknown case {case_id!r}"
            assert exp.v1_verdict == suite_by_id[case_id].expected_overall_verdict

        kr_exp = exp_by_id["case-03-gep45-kr-dev-export"]
        assert kr_exp.v1_verdict == VerdictStatus.PASS
        assert kr_exp.v2_verdict == VerdictStatus.FAIL
        assert kr_exp.must_flip is True

        for ctrl_id in (
            "case-01-us-saas-electronic",
            "case-02-cusma-router-import",
            "case-04-cbsa-royalty-included",
            "case-16-fr-gep45-crypto-export",
        ):
            ctrl = exp_by_id[ctrl_id]
            assert ctrl.must_flip is False
            assert ctrl.v1_verdict == ctrl.v2_verdict

        # Verify deterministic rule evaluation matches v1 -> v2 flip for case-03
        kr_case = suite_by_id["case-03-gep45-kr-dev-export"]
        spec = ExtractedTechSpec(
            uses_encryption=True,
            symmetric_key_bits=256,
            is_mass_market_retail=True,
            is_custom_bespoke_crypto=False,
        )
        v1_res = check_gac_export_controls(
            kr_case.transaction,
            spec,
            eligible_gep45_countries=DEFAULT_GEP45_COUNTRIES,
        )
        v2_res = check_gac_export_controls(
            kr_case.transaction,
            spec,
            eligible_gep45_countries=DEFAULT_GEP45_COUNTRIES - {"KR"},
        )
        assert v1_res[0].verdict == VerdictStatus.PASS
        assert v2_res[0].verdict == VerdictStatus.FAIL


class TestJudgeCalibrationSlice:
    def test_calibration_slice_has_20_balanced_valid_items(self) -> None:
        assert CALIBRATION_SLICE_PATH.is_file(), f"Missing {CALIBRATION_SLICE_PATH}"
        lines = [
            line.strip()
            for line in CALIBRATION_SLICE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) == 20

        items = [QaCalibrationItem.model_validate(json.loads(line)) for line in lines]
        item_ids = [item.item_id for item in items]
        assert len(item_ids) == len(set(item_ids))

        for item in items:
            assert item.question.strip()
            assert item.answer.strip()
            assert item.cited_texts

        # Ensure non-degenerate boolean distribution on all 3 rubric axes for Cohen's kappa
        assert any(i.human_groundedness for i in items)
        assert any(not i.human_groundedness for i in items)
        assert any(i.human_completeness for i in items)
        assert any(not i.human_completeness for i in items)
        assert any(i.human_actionability for i in items)
        assert any(not i.human_actionability for i in items)
