"""Wave 2 TDD Tests: Audit schemas, deterministic trade calculators, and YAML playbooks."""

from __future__ import annotations

import pytest

from compliance_copilot.audit.deterministic_rules import (
    DEFAULT_GEP45_COUNTRIES,
    check_cbsa_valuation_alignment,
    check_cusma_annex_5a,
    check_gac_export_controls,
    evaluate_cusma_rvc,
)
from compliance_copilot.audit.extractor import PacketExtractor
from compliance_copilot.audit.playbooks import PlaybookRegistry
from compliance_copilot.audit.schemas import (
    CandidateFinding,
    CitationClaim,
    DeterministicCheckResult,
    DriftCaseExpectation,
    DriftManifest,
    ExpectedObligationVerdict,
    ExpectedRetrievalTarget,
    ExtractedBomSummary,
    ExtractedCommercialInvoice,
    ExtractedContract,
    ExtractedCusmaCertificate,
    ExtractedDealPacket,
    ExtractedTechSpec,
    GoldenPacketCase,
    GoldenSuiteManifest,
    PlaybookObligation,
    QaCalibrationItem,
    TransactionProfile,
    VerifiedFinding,
)
from compliance_copilot.domain.models import (
    Authority,
    CitationSpan,
    DocumentRole,
    VerdictStatus,
)


def _valid_cusma_cert(**overrides: object) -> ExtractedCusmaCertificate:
    defaults: dict[str, object] = {
        "certifier_role": "exporter",
        "certifier_name": "Jane Doe",
        "certifier_title": "Trade Compliance Director",
        "exporter_name": "Maple Robotics Inc.",
        "producer_name": "Maple Robotics Inc.",
        "importer_name": "Acme US Corp.",
        "hs_classification": "8471.50",
        "origin_criterion": "B",
        "blanket_period": "2026-01-01 to 2026-12-31",
        "authorized_signature_date": "2026-01-05",
    }
    defaults.update(overrides)
    return ExtractedCusmaCertificate.model_validate(defaults)


def _valid_invoice(**overrides: object) -> ExtractedCommercialInvoice:
    defaults: dict[str, object] = {
        "declared_value_cad": 50000.0,
        "currency": "CAD",
        "includes_software_royalty": False,
        "includes_assists": False,
        "exporter_name": "US Vendor LLC",
        "importer_name": "Canadian Buyer Inc.",
        "hs_tariff_code": "8517.62.00",
        "country_of_origin": "US",
        "description_of_goods": "Enterprise Network Security Appliance",
    }
    defaults.update(overrides)
    return ExtractedCommercialInvoice.model_validate(defaults)


class TestAuditSchemas:
    def test_all_shared_schemas_instantiate_cleanly(self) -> None:
        tx = TransactionProfile(direction="import", product_kind="hybrid", cusma_claimed=True)
        contract = ExtractedContract(
            royalty_required=True,
            mandatory_software_royalty_cad=5000.0,
            assist_value_cad=1200.0,
            incoterm="DDP",
            governing_law="Ontario",
            evidence_quotes=["Buyer shall pay a mandatory software licence fee of CAD 5,000."],
        )
        invoice = _valid_invoice()
        cert = _valid_cusma_cert()
        spec = ExtractedTechSpec(
            uses_encryption=True,
            symmetric_key_bits=256,
            is_mass_market_retail=True,
        )
        bom = ExtractedBomSummary(
            transaction_value_cad=1000.0,
            net_cost_cad=800.0,
            non_originating_value_cad=300.0,
            hs_tariff_change_satisfied=True,
        )
        packet = ExtractedDealPacket(
            session_id="sess-1",
            transaction=tx,
            contract=contract,
            invoice=invoice,
            cusma_certificate=cert,
            tech_spec=spec,
            bom=bom,
            raw_sections_by_doc={"contract": "Section 4.2 Royalty"},
        )
        assert packet.transaction.direction == "import"

        check = DeterministicCheckResult(
            rule_id="CBSA-D13-ROYALTY-INCLUSION",
            authority=Authority.CBSA,
            rule_title="Royalty Inclusion",
            verdict=VerdictStatus.FAIL,
            rationale="Royalty omitted.",
        )
        assert check.verdict == VerdictStatus.FAIL

        obligation = PlaybookObligation(
            obligation_id="CBSA-D13-ROYALTY-INCLUSION",
            authority=Authority.CBSA,
            title="Royalty Inclusion",
            query_hint="D13-4-7 royalties",
            deterministic_rule_ids=["CBSA-D13-ROYALTY-INCLUSION"],
        )
        assert obligation.requires_llm_adjudication is False

        claim = CitationClaim(
            doc_id="CBSA-D13-4-7",
            section_id="D13-4-7-Sec-12",
            verbatim_quote="Royalties and licence fees required as a condition of sale.",
        )
        cand = CandidateFinding(
            obligation_id="CBSA-D13-ROYALTY-INCLUSION",
            verdict=VerdictStatus.FAIL,
            rationale="Omitted.",
            citations=[claim],
        )
        verified = VerifiedFinding(
            obligation_id=cand.obligation_id,
            authority=cand.authority,
            rule_title="Royalty",
            verdict=VerdictStatus.FAIL,
            rationale=cand.rationale,
            citations=[
                CitationSpan(
                    doc_id=claim.doc_id,
                    authority=Authority.CBSA,
                    section_id=claim.section_id,
                    verbatim_quote=claim.verbatim_quote,
                    verified=True,
                )
            ],
        )
        assert verified.citations[0].verified is True

        golden_case = GoldenPacketCase(
            case_id="case-01",
            title="Compliant Import",
            category="compliant_control",
            packet_dir="data/evals/packets/case-01",
            document_files=["invoice.md"],
            transaction=tx,
            expected_overall_verdict=VerdictStatus.PASS,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                )
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="D1-4-1",
                    section_id="D1-4-1",
                    required_xref_section_ids=[],
                )
            ],
        )
        suite = GoldenSuiteManifest(cases=[golden_case])
        assert len(suite.cases) == 1

        drift = DriftManifest(
            expectations=[
                DriftCaseExpectation(
                    case_id="case-09",
                    v1_verdict=VerdictStatus.PASS,
                    v2_verdict=VerdictStatus.FAIL,
                    must_flip=True,
                    reason="Country removed from GEP-45.",
                )
            ]
        )
        assert drift.expectations[0].must_flip is True

        qa_item = QaCalibrationItem(
            item_id="qa-1",
            session_id="sess-1",
            question="Are royalties dutiable?",
            answer="Yes, under D13-4-7.",
            cited_texts=["Royalties required as a condition of sale."],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        )
        assert qa_item.human_groundedness is True


class TestGacExportControls:
    def test_import_direction_skips_export_checks(self) -> None:
        tx = TransactionProfile(
            direction="import",
            product_kind="hybrid",
            origin_country="CN",
            destination_country="CA",
            is_us_origin_item=True,
            end_user_type="military",
        )
        results = check_gac_export_controls(tx, spec=None)
        assert results == []

    def test_export_with_missing_spec_returns_insufficient_evidence(self) -> None:
        tx = TransactionProfile(
            direction="export",
            product_kind="hardware",
            destination_country="US",
        )
        results = check_gac_export_controls(tx, spec=None)
        crypto = next(r for r in results if r.rule_id == "GAC-CRYPTO-THRESHOLD")
        assert crypto.verdict == VerdictStatus.INSUFFICIENT_EVIDENCE

    @pytest.mark.parametrize(
        ("key_bits", "mass_market"),
        [
            (None, True),
            (256, None),
            (None, None),
        ],
    )
    def test_rf3_ambiguous_encryption_never_passes(
        self, key_bits: int | None, mass_market: bool | None
    ) -> None:
        tx = TransactionProfile(
            direction="export",
            product_kind="software",
            destination_country="US",
        )
        spec = ExtractedTechSpec(
            uses_encryption=True,
            symmetric_key_bits=key_bits,
            is_mass_market_retail=mass_market,
            encryption_description="AES encryption",
        )
        results = check_gac_export_controls(tx, spec)
        crypto = next(r for r in results if r.rule_id == "GAC-CRYPTO-THRESHOLD")
        assert crypto.verdict == VerdictStatus.INSUFFICIENT_EVIDENCE

    @pytest.mark.parametrize("bad_bits", [0, -128])
    def test_rf3_non_positive_key_bits_never_passes(self, bad_bits: int) -> None:
        tx = TransactionProfile(
            direction="export",
            product_kind="software",
            destination_country="US",
            end_user_type="commercial",
        )
        spec = ExtractedTechSpec(
            uses_encryption=True,
            symmetric_key_bits=bad_bits,
            is_mass_market_retail=False,
        )
        results = check_gac_export_controls(tx, spec)
        crypto = next(r for r in results if r.rule_id == "GAC-CRYPTO-THRESHOLD")
        assert crypto.verdict == VerdictStatus.INSUFFICIENT_EVIDENCE

    def test_rf3_extractor_prose_negation_and_lookup_bypass_regressions(self) -> None:
        extractor = PacketExtractor()
        tx_cn = TransactionProfile(
            direction="export",
            product_kind="hybrid",
            origin_country="CA",
            destination_country="CN",
            end_user_type="commercial",
        )

        # Case 1: negated legacy phrase must not mask active AES-256 encryption -> FAIL to CN
        pkt_1 = extractor.extract(
            session_id="rf3-case-1",
            documents=[
                (
                    DocumentRole.TECH_SPEC,
                    "Legacy telemetry mode: no encryption. Primary transport mode: AES-256 "
                    "encryption.\nis_mass_market_retail: true",
                )
            ],
            tx=tx_cn,
        )
        assert pkt_1.tech_spec is not None
        assert pkt_1.tech_spec.uses_encryption is True
        assert pkt_1.tech_spec.symmetric_key_bits == 256
        res_1 = check_gac_export_controls(tx_cn, pkt_1.tech_spec)
        assert (
            next(r for r in res_1 if r.rule_id == "GAC-CRYPTO-THRESHOLD").verdict
            == VerdictStatus.FAIL
        )

        # Case 2: unrelated "Non-encryption note: no" must not suppress Algorithm: AES-256
        pkt_2 = extractor.extract(
            session_id="rf3-case-2",
            documents=[
                (
                    DocumentRole.TECH_SPEC,
                    "Non-encryption note: no\nAlgorithm: AES-256\nis_mass_market_retail: true",
                )
            ],
            tx=tx_cn,
        )
        assert pkt_2.tech_spec is not None
        assert pkt_2.tech_spec.uses_encryption is True
        assert pkt_2.tech_spec.symmetric_key_bits == 256
        res_2 = check_gac_export_controls(tx_cn, pkt_2.tech_spec)
        assert (
            next(r for r in res_2 if r.rule_id == "GAC-CRYPTO-THRESHOLD").verdict
            == VerdictStatus.FAIL
        )

        # Case 3: explicit key_length: unspecified must stay None despite 128-bit in prose
        tx_us = TransactionProfile(
            direction="export",
            product_kind="software",
            origin_country="CA",
            destination_country="US",
            end_user_type="commercial",
        )
        pkt_3 = extractor.extract(
            session_id="rf3-case-3",
            documents=[
                (
                    DocumentRole.TECH_SPEC,
                    "uses_encryption: true\n"
                    "key_length: unspecified\n"
                    "is_mass_market_retail: false\n"
                    "Supports 128-bit peer sessions.",
                )
            ],
            tx=tx_us,
        )
        assert pkt_3.tech_spec is not None
        assert pkt_3.tech_spec.uses_encryption is True
        assert pkt_3.tech_spec.symmetric_key_bits is None
        res_3 = check_gac_export_controls(tx_us, pkt_3.tech_spec)
        assert (
            next(r for r in res_3 if r.rule_id == "GAC-CRYPTO-THRESHOLD").verdict
            == VerdictStatus.INSUFFICIENT_EVIDENCE
        )

        # Case 4: "32-bit ARM microcontroller with AES encryption." must not misparse 32
        pkt_4 = extractor.extract(
            session_id="rf3-case-4",
            documents=[
                (
                    DocumentRole.TECH_SPEC,
                    "32-bit ARM microcontroller with AES encryption.\nMass-Market Retail: true",
                )
            ],
            tx=tx_us,
        )
        assert pkt_4.tech_spec is not None
        assert pkt_4.tech_spec.uses_encryption is True
        assert pkt_4.tech_spec.symmetric_key_bits is None
        res_4 = check_gac_export_controls(tx_us, pkt_4.tech_spec)
        assert (
            next(r for r in res_4 if r.rule_id == "GAC-CRYPTO-THRESHOLD").verdict
            == VerdictStatus.INSUFFICIENT_EVIDENCE
        )

    def test_rf3_extractor_32bit_arm_with_label_and_contradiction_bypasses(self) -> None:
        extractor = PacketExtractor()
        tx_de = TransactionProfile(
            direction="export",
            product_kind="hybrid",
            origin_country="CA",
            destination_country="DE",
            end_user_type="commercial",
        )
        tx_cn = TransactionProfile(
            direction="export",
            product_kind="hybrid",
            origin_country="CA",
            destination_country="CN",
            end_user_type="commercial",
        )

        # Gate 1 Reproducer: "Encryption: 32-bit ARM..." must NOT extract 32 or false-clear
        pkt_arm = extractor.extract(
            session_id="rf3-arm-label",
            documents=[
                (
                    DocumentRole.TECH_SPEC,
                    "Encryption: 32-bit ARM microcontroller with AES encryption.\n"
                    "Mass-Market Retail: true",
                )
            ],
            tx=tx_de,
        )
        assert pkt_arm.tech_spec is not None
        assert pkt_arm.tech_spec.uses_encryption is True
        assert pkt_arm.tech_spec.symmetric_key_bits is None
        res_arm = check_gac_export_controls(tx_de, pkt_arm.tech_spec)
        assert (
            next(r for r in res_arm if r.rule_id == "GAC-CRYPTO-THRESHOLD").verdict
            == VerdictStatus.INSUFFICIENT_EVIDENCE
        )

        # Contradiction bypasses -> positive AES-256 evidence must win and FAIL to CN
        contradiction_specs = [
            "Legacy encryption used: no\nPrimary module: AES-256 encryption\n"
            "is_mass_market_retail: true",
            "Hardware uses encryption: false\nSoftware payload uses AES-256 encryption\n"
            "is_mass_market_retail: true",
            "Legacy key length: 40\nPrimary mode: AES-256\nis_mass_market_retail: true",
            "uses_encryption: false\nTransport layer uses AES-256 encryption.\n"
            "is_mass_market_retail: true",
        ]
        for idx, spec_text in enumerate(contradiction_specs):
            pkt = extractor.extract(
                session_id=f"rf3-contra-{idx}",
                documents=[(DocumentRole.TECH_SPEC, spec_text)],
                tx=tx_cn,
            )
            assert pkt.tech_spec is not None
            assert pkt.tech_spec.uses_encryption is True, spec_text
            assert pkt.tech_spec.symmetric_key_bits == 256, spec_text
            res = check_gac_export_controls(tx_cn, pkt.tech_spec)
            assert (
                next(r for r in res if r.rule_id == "GAC-CRYPTO-THRESHOLD").verdict
                == VerdictStatus.FAIL
            ), spec_text

    def test_bespoke_crypto_requires_expert_ruling(self) -> None:
        tx = TransactionProfile(
            direction="export",
            product_kind="software",
            destination_country="US",
        )
        spec = ExtractedTechSpec(
            uses_encryption=True,
            symmetric_key_bits=256,
            is_mass_market_retail=False,
            is_custom_bespoke_crypto=True,
        )
        results = check_gac_export_controls(tx, spec)
        crypto = next(r for r in results if r.rule_id == "GAC-CRYPTO-THRESHOLD")
        assert crypto.verdict == VerdictStatus.REQUIRES_EXPERT_RULING

    @pytest.mark.parametrize("end_user", ["military", "government"])
    def test_military_or_government_end_user_with_controlled_crypto_fails(
        self, end_user: str
    ) -> None:
        tx = TransactionProfile(
            direction="export",
            product_kind="hybrid",
            destination_country="DE",
            end_user_type=end_user,  # type: ignore[arg-type]
        )
        spec = ExtractedTechSpec(
            uses_encryption=True,
            symmetric_key_bits=256,
            is_mass_market_retail=False,
        )
        results = check_gac_export_controls(tx, spec)
        crypto = next(r for r in results if r.rule_id == "GAC-CRYPTO-THRESHOLD")
        assert crypto.verdict == VerdictStatus.FAIL

    @pytest.mark.parametrize("dest", ["CN", "RU", "IR"])
    def test_non_gep45_country_with_controlled_crypto_fails(self, dest: str) -> None:
        assert dest not in DEFAULT_GEP45_COUNTRIES
        tx = TransactionProfile(
            direction="export",
            product_kind="software",
            destination_country=dest,
            end_user_type="commercial",
        )
        spec = ExtractedTechSpec(
            uses_encryption=True,
            symmetric_key_bits=256,
            is_mass_market_retail=True,
        )
        results = check_gac_export_controls(tx, spec)
        crypto = next(r for r in results if r.rule_id == "GAC-CRYPTO-THRESHOLD")
        assert crypto.verdict == VerdictStatus.FAIL

    def test_unknown_end_user_with_controlled_crypto_returns_insufficient_evidence(self) -> None:
        tx = TransactionProfile(
            direction="export",
            product_kind="software",
            destination_country="DE",
            end_user_type="unknown",
        )
        spec = ExtractedTechSpec(
            uses_encryption=True,
            symmetric_key_bits=256,
            is_mass_market_retail=False,
        )
        results = check_gac_export_controls(tx, spec)
        crypto = next(r for r in results if r.rule_id == "GAC-CRYPTO-THRESHOLD")
        assert crypto.verdict == VerdictStatus.INSUFFICIENT_EVIDENCE

    def test_eligible_gep45_country_and_custom_override_for_drift(self) -> None:
        tx = TransactionProfile(
            direction="export",
            product_kind="software",
            destination_country="DE",
            end_user_type="commercial",
        )
        spec = ExtractedTechSpec(
            uses_encryption=True,
            symmetric_key_bits=256,
            is_mass_market_retail=False,
        )
        v1_results = check_gac_export_controls(tx, spec)
        assert next(r for r in v1_results if r.rule_id == "GAC-CRYPTO-THRESHOLD").verdict == (
            VerdictStatus.PASS
        )

        # Simulate GEP-45 amendment removing DE from eligible countries
        v2_countries = DEFAULT_GEP45_COUNTRIES - {"DE"}
        v2_results = check_gac_export_controls(tx, spec, eligible_gep45_countries=v2_countries)
        assert next(r for r in v2_results if r.rule_id == "GAC-CRYPTO-THRESHOLD").verdict == (
            VerdictStatus.FAIL
        )

    def test_us_origin_item_reexport_to_non_us_fails_item_5400(self) -> None:
        tx = TransactionProfile(
            direction="export",
            product_kind="hardware",
            origin_country="US",
            destination_country="FR",
            is_us_origin_item=True,
        )
        spec = ExtractedTechSpec(uses_encryption=False)
        results = check_gac_export_controls(tx, spec)
        item_5400 = next(r for r in results if r.rule_id == "GAC-ITEM-5400-US-ORIGIN")
        assert item_5400.verdict == VerdictStatus.FAIL
        assert item_5400.authority == Authority.GAC

    def test_us_origin_item_export_to_us_passes_item_5400(self) -> None:
        tx = TransactionProfile(
            direction="export",
            product_kind="hardware",
            origin_country="US",
            destination_country="US",
            is_us_origin_item=True,
        )
        spec = ExtractedTechSpec(uses_encryption=False)
        results = check_gac_export_controls(tx, spec)
        item_5400 = next(r for r in results if r.rule_id == "GAC-ITEM-5400-US-ORIGIN")
        assert item_5400.verdict == VerdictStatus.PASS


class TestCusmaRules:
    def test_annex_5a_not_claimed_returns_empty(self) -> None:
        assert check_cusma_annex_5a(cert=None, cusma_claimed=False) == []

    def test_annex_5a_claimed_without_cert_fails(self) -> None:
        results = check_cusma_annex_5a(cert=None, cusma_claimed=True)
        assert len(results) == 1
        assert results[0].rule_id == "CUSMA-ANNEX-5A"
        assert results[0].verdict == VerdictStatus.FAIL

    def test_annex_5a_complete_cert_passes(self) -> None:
        cert = _valid_cusma_cert()
        results = check_cusma_annex_5a(cert=cert, cusma_claimed=True)
        assert len(results) == 1
        assert results[0].verdict == VerdictStatus.PASS

    def test_annex_5a_single_shipment_without_blanket_period_passes(self) -> None:
        cert = _valid_cusma_cert(blanket_period=None)
        results = check_cusma_annex_5a(cert=cert, cusma_claimed=True)
        assert len(results) == 1
        assert results[0].verdict == VerdictStatus.PASS

    @pytest.mark.parametrize(
        "missing_field",
        [
            "certifier_role",
            "certifier_name",
            "certifier_title",
            "exporter_name",
            "producer_name",
            "importer_name",
            "hs_classification",
            "origin_criterion",
            "authorized_signature_date",
        ],
    )
    def test_annex_5a_missing_mandatory_field_fails(self, missing_field: str) -> None:
        cert = _valid_cusma_cert(**{missing_field: None})
        results = check_cusma_annex_5a(cert=cert, cusma_claimed=True)
        assert len(results) == 1
        assert results[0].verdict == VerdictStatus.FAIL
        assert missing_field in results[0].evidence_facts["missing_fields"]

    def test_rvc_incomplete_bom_returns_insufficient_evidence(self) -> None:
        assert evaluate_cusma_rvc(None)[0].verdict == VerdictStatus.INSUFFICIENT_EVIDENCE
        missing_non_orig = ExtractedBomSummary(transaction_value_cad=1000.0)
        assert (
            evaluate_cusma_rvc(missing_non_orig)[0].verdict
            == VerdictStatus.INSUFFICIENT_EVIDENCE
        )
        missing_denom = ExtractedBomSummary(non_originating_value_cad=200.0)
        assert (
            evaluate_cusma_rvc(missing_denom)[0].verdict
            == VerdictStatus.INSUFFICIENT_EVIDENCE
        )

    def test_rvc_transaction_value_and_net_cost_thresholds(self) -> None:
        # TV = (1000 - 400) / 1000 = 60.0% -> PASS
        tv_pass = ExtractedBomSummary(transaction_value_cad=1000.0, non_originating_value_cad=400.0)
        res_tv_pass = evaluate_cusma_rvc(tv_pass)[0]
        assert res_tv_pass.verdict == VerdictStatus.PASS
        assert res_tv_pass.evidence_facts["tv_rvc_pct"] == pytest.approx(60.0)

        # TV = (1000 - 401) / 1000 = 59.9% -> FAIL
        tv_fail = ExtractedBomSummary(transaction_value_cad=1000.0, non_originating_value_cad=401.0)
        assert evaluate_cusma_rvc(tv_fail)[0].verdict == VerdictStatus.FAIL

        # NC = (1000 - 500) / 1000 = 50.0% -> PASS
        nc_pass = ExtractedBomSummary(net_cost_cad=1000.0, non_originating_value_cad=500.0)
        res_nc_pass = evaluate_cusma_rvc(nc_pass)[0]
        assert res_nc_pass.verdict == VerdictStatus.PASS
        assert res_nc_pass.evidence_facts["nc_rvc_pct"] == pytest.approx(50.0)

        # NC = (1000 - 501) / 1000 = 49.9% -> FAIL
        nc_fail = ExtractedBomSummary(net_cost_cad=1000.0, non_originating_value_cad=501.0)
        assert evaluate_cusma_rvc(nc_fail)[0].verdict == VerdictStatus.FAIL

    def test_rvc_de_minimis_10_percent_rescues_or_fails_tariff_shift(self) -> None:
        # Tariff shift failed, non-originating = 10% of TV -> PASS via de minimis
        dm_pass = ExtractedBomSummary(
            transaction_value_cad=1000.0,
            non_originating_value_cad=100.0,
            hs_tariff_change_satisfied=False,
        )
        res_dm_pass = evaluate_cusma_rvc(dm_pass)[0]
        assert res_dm_pass.verdict == VerdictStatus.PASS
        assert res_dm_pass.evidence_facts["de_minimis_satisfied"] is True

        # Tariff shift failed, non-originating = 10.5% of TV -> FAIL even though TV RVC is 89.5%
        dm_fail = ExtractedBomSummary(
            transaction_value_cad=1000.0,
            non_originating_value_cad=105.0,
            hs_tariff_change_satisfied=False,
        )
        res_dm_fail = evaluate_cusma_rvc(dm_fail)[0]
        assert res_dm_fail.verdict == VerdictStatus.FAIL
        assert res_dm_fail.evidence_facts["de_minimis_satisfied"] is False


class TestCbsaValuationAlignment:
    def test_missing_invoice_fails_ci1_completeness(self) -> None:
        results = check_cbsa_valuation_alignment(contract=None, invoice=None)
        ci1 = next(r for r in results if r.rule_id == "CBSA-D1-4-1-CI1-COMPLETENESS")
        assert ci1.verdict == VerdictStatus.FAIL

    @pytest.mark.parametrize(
        "missing_field",
        [
            "declared_value_cad",
            "exporter_name",
            "importer_name",
            "hs_tariff_code",
            "country_of_origin",
            "description_of_goods",
        ],
    )
    def test_missing_ci1_field_fails(self, missing_field: str) -> None:
        invoice = _valid_invoice(**{missing_field: None})
        results = check_cbsa_valuation_alignment(contract=None, invoice=invoice)
        ci1 = next(r for r in results if r.rule_id == "CBSA-D1-4-1-CI1-COMPLETENESS")
        assert ci1.verdict == VerdictStatus.FAIL
        assert missing_field in ci1.evidence_facts["missing_fields"]

    def test_omitted_mandatory_software_royalty_fails(self) -> None:
        contract = ExtractedContract(
            royalty_required=True,
            mandatory_software_royalty_cad=12500.0,
        )
        invoice = _valid_invoice(includes_software_royalty=False)
        results = check_cbsa_valuation_alignment(contract=contract, invoice=invoice)
        royalty = next(r for r in results if r.rule_id == "CBSA-D13-ROYALTY-INCLUSION")
        assert royalty.verdict == VerdictStatus.FAIL
        assert royalty.authority == Authority.CBSA

    def test_included_mandatory_software_royalty_passes(self) -> None:
        contract = ExtractedContract(
            royalty_required=True,
            mandatory_software_royalty_cad=12500.0,
        )
        invoice = _valid_invoice(includes_software_royalty=True)
        results = check_cbsa_valuation_alignment(contract=contract, invoice=invoice)
        royalty = next(r for r in results if r.rule_id == "CBSA-D13-ROYALTY-INCLUSION")
        assert royalty.verdict == VerdictStatus.PASS

    def test_omitted_assists_fails_and_included_passes(self) -> None:
        contract = ExtractedContract(assist_value_cad=3500.0)
        invoice_missing = _valid_invoice(includes_assists=False)
        res_fail = check_cbsa_valuation_alignment(contract=contract, invoice=invoice_missing)
        assist_fail = next(r for r in res_fail if r.rule_id == "CBSA-D13-ASSISTS-INCLUSION")
        assert assist_fail.verdict == VerdictStatus.FAIL

        invoice_ok = _valid_invoice(includes_assists=True)
        res_pass = check_cbsa_valuation_alignment(contract=contract, invoice=invoice_ok)
        assist_pass = next(r for r in res_pass if r.rule_id == "CBSA-D13-ASSISTS-INCLUSION")
        assert assist_pass.verdict == VerdictStatus.PASS


class TestPlaybookRegistry:
    def test_loads_versioned_yaml_playbooks_and_selects_checks(self) -> None:
        registry = PlaybookRegistry()
        all_obs = registry.all_obligations()
        assert len(all_obs) >= 7

        # Import without CUSMA -> CBSA only
        import_packet = ExtractedDealPacket(
            transaction=TransactionProfile(
                direction="import",
                product_kind="hybrid",
                cusma_claimed=False,
            )
        )
        import_checks = registry.select_checks(import_packet)
        assert import_checks
        assert all(o.authority == Authority.CBSA for o in import_checks)

        # Import with CUSMA -> CBSA + CUSMA
        cusma_import_packet = ExtractedDealPacket(
            transaction=TransactionProfile(
                direction="import",
                product_kind="hardware",
                cusma_claimed=True,
            )
        )
        cusma_checks = registry.select_checks(cusma_import_packet)
        authorities = {o.authority for o in cusma_checks}
        assert authorities == {Authority.CBSA, Authority.CUSMA}

        # Export without US-origin -> GAC-CRYPTO-THRESHOLD only (no Item 5400, no CBSA)
        export_packet = ExtractedDealPacket(
            transaction=TransactionProfile(
                direction="export",
                product_kind="software",
                destination_country="DE",
                is_us_origin_item=False,
            )
        )
        export_ids = {o.obligation_id for o in registry.select_checks(export_packet)}
        assert "GAC-CRYPTO-THRESHOLD" in export_ids
        assert "GAC-ITEM-5400-US-ORIGIN" not in export_ids
        assert "CBSA-D1-4-1-CI1-COMPLETENESS" not in export_ids

        # Export with US-origin item -> includes GAC-ITEM-5400-US-ORIGIN
        us_export_packet = ExtractedDealPacket(
            transaction=TransactionProfile(
                direction="export",
                product_kind="hardware",
                origin_country="US",
                destination_country="FR",
                is_us_origin_item=True,
            )
        )
        us_export_ids = {o.obligation_id for o in registry.select_checks(us_export_packet)}
        assert {"GAC-CRYPTO-THRESHOLD", "GAC-ITEM-5400-US-ORIGIN"}.issubset(us_export_ids)
