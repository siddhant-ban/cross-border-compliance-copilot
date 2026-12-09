"""Deterministic compliance calculators for CBSA, CUSMA, and GAC trade rules."""

from __future__ import annotations

from compliance_copilot.audit.schemas import (
    DeterministicCheckResult,
    ExtractedBomSummary,
    ExtractedCommercialInvoice,
    ExtractedContract,
    ExtractedCusmaCertificate,
    ExtractedTechSpec,
    TransactionProfile,
)
from compliance_copilot.domain.models import Authority, VerdictStatus

# Wassenaar / allied General Export Permit No. 45 (GEP-45) eligible destination ISO-2 codes.
# Explicitly excludes controlled/sanctioned destinations (e.g., CN, RU, IR, KP, BY, SY, VE, MM).
DEFAULT_GEP45_COUNTRIES: frozenset[str] = frozenset(
    {
        "AT",
        "AU",
        "BE",
        "BG",
        "CA",
        "CH",
        "CZ",
        "DE",
        "DK",
        "EE",
        "ES",
        "FI",
        "FR",
        "GB",
        "GR",
        "HR",
        "HU",
        "IE",
        "IS",
        "IT",
        "JP",
        "KR",
        "LT",
        "LU",
        "LV",
        "MT",
        "NL",
        "NO",
        "NZ",
        "PL",
        "PT",
        "RO",
        "SE",
        "SI",
        "SK",
        "US",
    }
)

_ANNEX_5A_MANDATORY_FIELDS: tuple[str, ...] = (
    "certifier_role",
    "certifier_name",
    "certifier_title",
    "exporter_name",
    "producer_name",
    "importer_name",
    "hs_classification",
    "origin_criterion",
    "authorized_signature_date",
)

_CI1_MANDATORY_FIELDS: tuple[str, ...] = (
    "declared_value_cad",
    "exporter_name",
    "importer_name",
    "hs_tariff_code",
    "country_of_origin",
    "description_of_goods",
)

_FLOAT_TOLERANCE = 1e-9


def _is_present(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def check_cusma_annex_5a(
    cert: ExtractedCusmaCertificate | None,
    cusma_claimed: bool,
) -> list[DeterministicCheckResult]:
    """Validate the 9 mandatory CUSMA Annex 5-A minimum data elements when CUSMA is claimed."""
    if not cusma_claimed:
        return []

    if cert is None:
        return [
            DeterministicCheckResult(
                rule_id="CUSMA-ANNEX-5A",
                authority=Authority.CUSMA,
                rule_title="CUSMA Annex 5-A Certification of Origin Minimum Data Elements",
                verdict=VerdictStatus.FAIL,
                severity="high",
                rationale=(
                    "CUSMA preferential tariff treatment is claimed, but no CUSMA "
                    "Certification of Origin was provided in the deal packet."
                ),
                remediation=(
                    "Obtain and retain a completed, signed CUSMA Certification of Origin "
                    "containing all Annex 5-A minimum data elements."
                ),
                evidence_facts={
                    "cusma_claimed": True,
                    "certificate_present": False,
                    "missing_fields": list(_ANNEX_5A_MANDATORY_FIELDS),
                },
                target_section_ids=["CUSMA-5A", "CUSMA-5"],
            )
        ]

    missing_fields = [
        field for field in _ANNEX_5A_MANDATORY_FIELDS if not _is_present(getattr(cert, field))
    ]
    evidence = {
        "cusma_claimed": True,
        "certificate_present": True,
        "missing_fields": missing_fields,
        "blanket_period": cert.blanket_period,
        "origin_criterion": cert.origin_criterion,
    }

    if missing_fields:
        return [
            DeterministicCheckResult(
                rule_id="CUSMA-ANNEX-5A",
                authority=Authority.CUSMA,
                rule_title="CUSMA Annex 5-A Certification of Origin Minimum Data Elements",
                verdict=VerdictStatus.FAIL,
                severity="high",
                rationale=(
                    "CUSMA Certification of Origin is missing mandatory Annex 5-A element(s): "
                    + ", ".join(missing_fields)
                    + "."
                ),
                remediation=(
                    "Amend the CUSMA Certification of Origin to supply all missing Annex 5-A "
                    "fields and an authorized signature/date before claiming preferential duty."
                ),
                evidence_facts=evidence,
                target_section_ids=["CUSMA-5A", "CUSMA-5"],
            )
        ]

    return [
        DeterministicCheckResult(
            rule_id="CUSMA-ANNEX-5A",
            authority=Authority.CUSMA,
            rule_title="CUSMA Annex 5-A Certification of Origin Minimum Data Elements",
            verdict=VerdictStatus.PASS,
            severity="high",
            rationale=(
                "All mandatory CUSMA Annex 5-A minimum data elements and signature are present."
            ),
            evidence_facts=evidence,
            target_section_ids=["CUSMA-5A", "CUSMA-5"],
        )
    ]


def evaluate_cusma_rvc(
    bom: ExtractedBomSummary | None,
    required_tv_pct: float = 60.0,
    required_nc_pct: float = 50.0,
) -> list[DeterministicCheckResult]:
    """Evaluate CUSMA Regional Value Content (TV >= 60%, NC >= 50%) and 10% de minimis."""
    if bom is None:
        return [
            DeterministicCheckResult(
                rule_id="CUSMA-RVC-COMPLIANCE",
                authority=Authority.CUSMA,
                rule_title="CUSMA Regional Value Content & 10% De Minimis Rule",
                verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                severity="high",
                rationale=(
                    "Bill of Materials (BOM) summary is missing; Regional Value Content "
                    "and de minimis cannot be calculated."
                ),
                remediation=(
                    "Provide a costed BOM with transaction value or net cost and "
                    "non-originating material value."
                ),
                evidence_facts={"bom_present": False},
                target_section_ids=["CUSMA-4", "CUSMA-4B"],
            )
        ]

    non_orig = bom.non_originating_value_cad
    tv = bom.transaction_value_cad
    nc = bom.net_cost_cad
    valid_tv = tv is not None and tv > 0.0
    valid_nc = nc is not None and nc > 0.0

    if non_orig is None or non_orig < 0.0 or (not valid_tv and not valid_nc):
        return [
            DeterministicCheckResult(
                rule_id="CUSMA-RVC-COMPLIANCE",
                authority=Authority.CUSMA,
                rule_title="CUSMA Regional Value Content & 10% De Minimis Rule",
                verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                severity="high",
                rationale=(
                    "Incomplete BOM figures: non-originating material value and a positive "
                    "transaction value or net cost denominator are required."
                ),
                remediation=(
                    "Supply non_originating_value_cad together with positive transaction_value_cad "
                    "or net_cost_cad figures."
                ),
                evidence_facts={
                    "bom_present": True,
                    "transaction_value_cad": tv,
                    "net_cost_cad": nc,
                    "non_originating_value_cad": non_orig,
                },
                target_section_ids=["CUSMA-4", "CUSMA-4B"],
            )
        ]

    tv_rvc_pct: float | None = ((tv - non_orig) / tv) * 100.0 if tv is not None and tv > 0 else None
    nc_rvc_pct: float | None = ((nc - non_orig) / nc) * 100.0 if nc is not None and nc > 0 else None
    de_minimis_ratio: float | None = non_orig / tv if tv is not None and tv > 0 else None
    de_minimis_satisfied: bool | None = (
        de_minimis_ratio <= 0.10 + _FLOAT_TOLERANCE if de_minimis_ratio is not None else None
    )

    tv_ok = tv_rvc_pct is not None and tv_rvc_pct + _FLOAT_TOLERANCE >= required_tv_pct
    nc_ok = nc_rvc_pct is not None and nc_rvc_pct + _FLOAT_TOLERANCE >= required_nc_pct

    evidence: dict[str, object] = {
        "bom_present": True,
        "transaction_value_cad": tv,
        "net_cost_cad": nc,
        "non_originating_value_cad": non_orig,
        "tv_rvc_pct": tv_rvc_pct,
        "nc_rvc_pct": nc_rvc_pct,
        "required_tv_pct": required_tv_pct,
        "required_nc_pct": required_nc_pct,
        "de_minimis_pct": (de_minimis_ratio * 100.0) if de_minimis_ratio is not None else None,
        "de_minimis_satisfied": de_minimis_satisfied,
        "hs_tariff_change_satisfied": bom.hs_tariff_change_satisfied,
    }

    if bom.hs_tariff_change_satisfied is False:
        if de_minimis_satisfied is True:
            return [
                DeterministicCheckResult(
                    rule_id="CUSMA-RVC-COMPLIANCE",
                    authority=Authority.CUSMA,
                    rule_title="CUSMA Regional Value Content & 10% De Minimis Rule",
                    verdict=VerdictStatus.PASS,
                    severity="high",
                    rationale=(
                        "HS tariff shift was not met, but non-originating content is within the "
                        f"10% CUSMA de minimis threshold ({de_minimis_ratio * 100.0:.2f}% <= 10%)."
                        if de_minimis_ratio is not None
                        else "De minimis satisfied."
                    ),
                    evidence_facts=evidence,
                    target_section_ids=["CUSMA-4", "CUSMA-4B"],
                )
            ]
        return [
            DeterministicCheckResult(
                rule_id="CUSMA-RVC-COMPLIANCE",
                authority=Authority.CUSMA,
                rule_title="CUSMA Regional Value Content & 10% De Minimis Rule",
                verdict=VerdictStatus.FAIL,
                severity="high",
                rationale=(
                    "HS tariff classification change failed and non-originating content exceeds "
                    "the 10% de minimis threshold."
                ),
                remediation=(
                    "Reduce non-originating material content to <= 10% of transaction value "
                    "or satisfy the product-specific tariff shift rule."
                ),
                evidence_facts=evidence,
                target_section_ids=["CUSMA-4", "CUSMA-4B"],
            )
        ]

    if tv_ok or nc_ok:
        return [
            DeterministicCheckResult(
                rule_id="CUSMA-RVC-COMPLIANCE",
                authority=Authority.CUSMA,
                rule_title="CUSMA Regional Value Content & 10% De Minimis Rule",
                verdict=VerdictStatus.PASS,
                severity="high",
                rationale="CUSMA Regional Value Content threshold is satisfied.",
                evidence_facts=evidence,
                target_section_ids=["CUSMA-4", "CUSMA-4B"],
            )
        ]

    return [
        DeterministicCheckResult(
            rule_id="CUSMA-RVC-COMPLIANCE",
            authority=Authority.CUSMA,
            rule_title="CUSMA Regional Value Content & 10% De Minimis Rule",
            verdict=VerdictStatus.FAIL,
            severity="high",
            rationale=(
                "CUSMA Regional Value Content is below required thresholds "
                f"(TV >= {required_tv_pct:.1f}%, NC >= {required_nc_pct:.1f}%)."
            ),
            remediation=(
                "Increase North American originating content or verify alternative cost "
                "accounting before claiming CUSMA preferential tariff treatment."
            ),
            evidence_facts=evidence,
            target_section_ids=["CUSMA-4", "CUSMA-4B"],
        )
    ]


def check_cbsa_valuation_alignment(
    contract: ExtractedContract | None,
    invoice: ExtractedCommercialInvoice | None,
) -> list[DeterministicCheckResult]:
    """Validate CBSA D1-4-1 CI1 completeness and D13-4-7 / D13-11-6 royalty/assist parity."""
    results: list[DeterministicCheckResult] = []

    if invoice is None:
        results.append(
            DeterministicCheckResult(
                rule_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                authority=Authority.CBSA,
                rule_title="CBSA D1-4-1 Commercial Invoice (CI1) Mandatory Data Elements",
                verdict=VerdictStatus.FAIL,
                severity="high",
                rationale="Commercial Invoice (CI1) is missing from the import deal packet.",
                remediation="Supply a complete Canada Customs Invoice (CI1) or commercial invoice.",
                evidence_facts={
                    "invoice_present": False,
                    "missing_fields": list(_CI1_MANDATORY_FIELDS),
                },
                target_section_ids=["D1-4-1"],
            )
        )
    else:
        missing_ci1 = []
        for field in _CI1_MANDATORY_FIELDS:
            val = getattr(invoice, field)
            if field == "declared_value_cad":
                if val is None or val <= 0.0:
                    missing_ci1.append(field)
            elif not _is_present(val):
                missing_ci1.append(field)

        if missing_ci1:
            results.append(
                DeterministicCheckResult(
                    rule_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    authority=Authority.CBSA,
                    rule_title="CBSA D1-4-1 Commercial Invoice (CI1) Mandatory Data Elements",
                    verdict=VerdictStatus.FAIL,
                    severity="high",
                    rationale=(
                        "Commercial invoice is missing mandatory CBSA D1-4-1 field(s): "
                        + ", ".join(missing_ci1)
                        + "."
                    ),
                    remediation=(
                        "Update the commercial invoice / CI1 with all mandatory CBSA fields."
                    ),
                    evidence_facts={
                        "invoice_present": True,
                        "missing_fields": missing_ci1,
                    },
                    target_section_ids=["D1-4-1"],
                )
            )
        else:
            results.append(
                DeterministicCheckResult(
                    rule_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    authority=Authority.CBSA,
                    rule_title="CBSA D1-4-1 Commercial Invoice (CI1) Mandatory Data Elements",
                    verdict=VerdictStatus.PASS,
                    severity="high",
                    rationale="All mandatory CBSA D1-4-1 commercial invoice fields are present.",
                    evidence_facts={
                        "invoice_present": True,
                        "missing_fields": [],
                        "declared_value_cad": invoice.declared_value_cad,
                    },
                    target_section_ids=["D1-4-1"],
                )
            )

    if contract is not None:
        royalty_amt = contract.mandatory_software_royalty_cad
        if royalty_amt > 0.0:
            if invoice is None:
                results.append(
                    DeterministicCheckResult(
                        rule_id="CBSA-D13-ROYALTY-INCLUSION",
                        authority=Authority.CBSA,
                        rule_title="CBSA D13-4-7 / D13-11-6 Mandatory Software Royalty Inclusion",
                        verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                        severity="critical",
                        rationale=(
                            f"Contract requires a mandatory software royalty of "
                            f"CAD {royalty_amt:,.2f}, but no commercial invoice was provided "
                            "to verify valuation inclusion."
                        ),
                        remediation="Provide the commercial invoice showing royalty inclusion.",
                        evidence_facts={"mandatory_software_royalty_cad": royalty_amt},
                        target_section_ids=["D13-4-7", "D13-11-6"],
                    )
                )
            elif not invoice.includes_software_royalty:
                results.append(
                    DeterministicCheckResult(
                        rule_id="CBSA-D13-ROYALTY-INCLUSION",
                        authority=Authority.CBSA,
                        rule_title="CBSA D13-4-7 / D13-11-6 Mandatory Software Royalty Inclusion",
                        verdict=VerdictStatus.FAIL,
                        severity="critical",
                        rationale=(
                            f"Contract mandates software royalty of CAD {royalty_amt:,.2f} as a "
                            "condition of sale, but the commercial invoice omits software "
                            "royalties from the declared value for duty."
                        ),
                        remediation=(
                            "Add the mandatory software royalty to the CBSA value for duty under "
                            "Customs Act s.48(5)(a)(iv) and Memoranda D13-4-7 / D13-11-6."
                        ),
                        evidence_facts={
                            "mandatory_software_royalty_cad": royalty_amt,
                            "includes_software_royalty": False,
                            "declared_value_cad": invoice.declared_value_cad,
                        },
                        target_section_ids=["D13-4-7", "D13-11-6"],
                    )
                )
            else:
                results.append(
                    DeterministicCheckResult(
                        rule_id="CBSA-D13-ROYALTY-INCLUSION",
                        authority=Authority.CBSA,
                        rule_title="CBSA D13-4-7 / D13-11-6 Mandatory Software Royalty Inclusion",
                        verdict=VerdictStatus.PASS,
                        severity="critical",
                        rationale=(
                            f"Mandatory software royalty (CAD {royalty_amt:,.2f}) is included in "
                            "the commercial invoice value for duty."
                        ),
                        evidence_facts={
                            "mandatory_software_royalty_cad": royalty_amt,
                            "includes_software_royalty": True,
                        },
                        target_section_ids=["D13-4-7", "D13-11-6"],
                    )
                )
        elif contract.royalty_required:
            if invoice is not None and invoice.includes_software_royalty:
                results.append(
                    DeterministicCheckResult(
                        rule_id="CBSA-D13-ROYALTY-INCLUSION",
                        authority=Authority.CBSA,
                        rule_title="CBSA D13-4-7 / D13-11-6 Mandatory Software Royalty Inclusion",
                        verdict=VerdictStatus.PASS,
                        severity="critical",
                        rationale=(
                            "Contractual royalty is confirmed included on the commercial invoice."
                        ),
                        evidence_facts={
                            "royalty_required": True,
                            "includes_software_royalty": True,
                        },
                        target_section_ids=["D13-4-7", "D13-11-6"],
                    )
                )
            else:
                results.append(
                    DeterministicCheckResult(
                        rule_id="CBSA-D13-ROYALTY-INCLUSION",
                        authority=Authority.CBSA,
                        rule_title="CBSA D13-4-7 / D13-11-6 Mandatory Software Royalty Inclusion",
                        verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                        severity="critical",
                        rationale=(
                            "Contract indicates a royalty obligation, but the royalty amount is "
                            "unspecified and invoice inclusion is not confirmed."
                        ),
                        remediation=(
                            "Quantify the royalty fee and confirm inclusion in value for duty."
                        ),
                        evidence_facts={
                            "royalty_required": True,
                            "mandatory_software_royalty_cad": royalty_amt,
                        },
                        target_section_ids=["D13-4-7", "D13-11-6"],
                    )
                )
        else:
            results.append(
                DeterministicCheckResult(
                    rule_id="CBSA-D13-ROYALTY-INCLUSION",
                    authority=Authority.CBSA,
                    rule_title="CBSA D13-4-7 / D13-11-6 Mandatory Software Royalty Inclusion",
                    verdict=VerdictStatus.PASS,
                    severity="critical",
                    rationale="No mandatory software royalty is required by the contract.",
                    evidence_facts={
                        "royalty_required": False,
                        "mandatory_software_royalty_cad": 0.0,
                    },
                    target_section_ids=["D13-4-7", "D13-11-6"],
                )
            )

        assist_amt = contract.assist_value_cad
        if assist_amt > 0.0:
            if invoice is None:
                results.append(
                    DeterministicCheckResult(
                        rule_id="CBSA-D13-ASSISTS-INCLUSION",
                        authority=Authority.CBSA,
                        rule_title="CBSA D13-4-7 Assists & Tooling Valuation Inclusion",
                        verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                        severity="high",
                        rationale=(
                            f"Contract identifies buyer assists of CAD {assist_amt:,.2f}, but no "
                            "commercial invoice was provided to verify valuation inclusion."
                        ),
                        remediation="Provide the commercial invoice confirming assist inclusion.",
                        evidence_facts={"assist_value_cad": assist_amt},
                        target_section_ids=["D13-4-7", "D13-11-6"],
                    )
                )
            elif not invoice.includes_assists:
                results.append(
                    DeterministicCheckResult(
                        rule_id="CBSA-D13-ASSISTS-INCLUSION",
                        authority=Authority.CBSA,
                        rule_title="CBSA D13-4-7 Assists & Tooling Valuation Inclusion",
                        verdict=VerdictStatus.FAIL,
                        severity="high",
                        rationale=(
                            f"Contract includes buyer assists of CAD {assist_amt:,.2f}, which are "
                            "omitted from the commercial invoice declared value."
                        ),
                        remediation=(
                            "Include the apportioned value of assists in the CBSA value for duty "
                            "under Memorandum D13-4-7."
                        ),
                        evidence_facts={
                            "assist_value_cad": assist_amt,
                            "includes_assists": False,
                        },
                        target_section_ids=["D13-4-7", "D13-11-6"],
                    )
                )
            else:
                results.append(
                    DeterministicCheckResult(
                        rule_id="CBSA-D13-ASSISTS-INCLUSION",
                        authority=Authority.CBSA,
                        rule_title="CBSA D13-4-7 Assists & Tooling Valuation Inclusion",
                        verdict=VerdictStatus.PASS,
                        severity="high",
                        rationale=(
                            f"Buyer assists (CAD {assist_amt:,.2f}) are included in declared value."
                        ),
                        evidence_facts={"assist_value_cad": assist_amt, "includes_assists": True},
                        target_section_ids=["D13-4-7", "D13-11-6"],
                    )
                )
        else:
            results.append(
                DeterministicCheckResult(
                    rule_id="CBSA-D13-ASSISTS-INCLUSION",
                    authority=Authority.CBSA,
                    rule_title="CBSA D13-4-7 Assists & Tooling Valuation Inclusion",
                    verdict=VerdictStatus.PASS,
                    severity="high",
                    rationale="No dutiable buyer assists are indicated in the contract.",
                    evidence_facts={"assist_value_cad": 0.0},
                    target_section_ids=["D13-4-7", "D13-11-6"],
                )
            )

    return results


def check_gac_export_controls(
    tx: TransactionProfile,
    spec: ExtractedTechSpec | None,
    eligible_gep45_countries: frozenset[str] = DEFAULT_GEP45_COUNTRIES,
) -> list[DeterministicCheckResult]:
    """Evaluate GAC ECL Category 5 Part 2 cryptography, GEP-45 eligibility, and ECL Item 5400."""
    if tx.direction == "import":
        return []

    results: list[DeterministicCheckResult] = []
    dest = tx.destination_country.strip().upper()
    eligible_normalized = {c.strip().upper() for c in eligible_gep45_countries}

    if tx.is_us_origin_item:
        if dest != "US":
            results.append(
                DeterministicCheckResult(
                    rule_id="GAC-ITEM-5400-US-ORIGIN",
                    authority=Authority.GAC,
                    rule_title="GAC ECL Item 5400 US-Origin Goods Re-Export Control",
                    verdict=VerdictStatus.FAIL,
                    severity="critical",
                    rationale=(
                        f"Re-export of US-origin item to destination {dest!r} requires a Canadian "
                        "Individual Export Permit under ECL Item 5400."
                    ),
                    remediation=(
                        "Apply for an Individual Export Permit under ECL Group 5 Item 5400 "
                        "through GAC EXCOL prior to shipment."
                    ),
                    evidence_facts={
                        "is_us_origin_item": True,
                        "destination_country": dest,
                    },
                    target_section_ids=["GAC-ITEM-5400", "GAC-ECL-5-2"],
                )
            )
        else:
            results.append(
                DeterministicCheckResult(
                    rule_id="GAC-ITEM-5400-US-ORIGIN",
                    authority=Authority.GAC,
                    rule_title="GAC ECL Item 5400 US-Origin Goods Re-Export Control",
                    verdict=VerdictStatus.PASS,
                    severity="critical",
                    rationale=(
                        "US-origin item is destined for the United States (Item 5400 exempt)."
                    ),
                    evidence_facts={"is_us_origin_item": True, "destination_country": dest},
                    target_section_ids=["GAC-ITEM-5400"],
                )
            )

    if spec is None:
        results.append(
            DeterministicCheckResult(
                rule_id="GAC-CRYPTO-THRESHOLD",
                authority=Authority.GAC,
                rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                severity="critical",
                rationale=(
                    "Technical specification is missing for an export transaction; cryptographic "
                    "parameters cannot be verified under ECL 5-2.A.2 / GEP-45."
                ),
                remediation=(
                    "Provide a technical specification stating whether encryption is used, "
                    "symmetric key length in bits, and mass-market retail status."
                ),
                evidence_facts={"spec_present": False, "destination_country": dest},
                target_section_ids=["GAC-ECL-5-2", "5-2.A.2", "GAC-GEP-45", "GEP-45-Sec-3"],
            )
        )
        return results

    if spec.is_custom_bespoke_crypto:
        if tx.end_user_type in {"military", "government"} or dest not in eligible_normalized:
            results.append(
                DeterministicCheckResult(
                    rule_id="GAC-CRYPTO-THRESHOLD",
                    authority=Authority.GAC,
                    rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                    verdict=VerdictStatus.FAIL,
                    severity="critical",
                    rationale=(
                        "Custom/bespoke cryptography to a military/government end-user or "
                        f"non-GEP-45 destination ({dest}) is ineligible for General Export Permit."
                    ),
                    remediation="Obtain an Individual Export Permit from Global Affairs Canada.",
                    evidence_facts={
                        "is_custom_bespoke_crypto": True,
                        "end_user_type": tx.end_user_type,
                        "destination_country": dest,
                    },
                    target_section_ids=["GAC-ECL-5-2", "5-2.A.2", "GAC-GEP-45", "GEP-45-Sec-3"],
                )
            )
        else:
            results.append(
                DeterministicCheckResult(
                    rule_id="GAC-CRYPTO-THRESHOLD",
                    authority=Authority.GAC,
                    rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                    verdict=VerdictStatus.REQUIRES_EXPERT_RULING,
                    severity="critical",
                    rationale=(
                        "Custom/bespoke cryptography requires an official GAC Export Controls "
                        "classification ruling and cannot be auto-cleared under Note 3 / GEP-41."
                    ),
                    remediation=(
                        "Request a formal GAC Technical Assessment / Advisory Opinion "
                        "before export."
                    ),
                    evidence_facts={
                        "is_custom_bespoke_crypto": True,
                        "symmetric_key_bits": spec.symmetric_key_bits,
                        "destination_country": dest,
                    },
                    target_section_ids=["GAC-ECL-5-2", "5-2.A.2", "GAC-GEP-45", "GEP-45-Sec-3"],
                )
            )
        return results

    if not spec.uses_encryption:
        results.append(
            DeterministicCheckResult(
                rule_id="GAC-CRYPTO-THRESHOLD",
                authority=Authority.GAC,
                rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                verdict=VerdictStatus.PASS,
                severity="high",
                rationale="Technical specification indicates no cryptographic functionality.",
                evidence_facts={"uses_encryption": False, "destination_country": dest},
                target_section_ids=["GAC-ECL-5-2", "5-2.A.2"],
            )
        )
        return results

    # RF-3 Guard: ambiguous encryption facts must NEVER false-clear.
    if spec.symmetric_key_bits is None or spec.is_mass_market_retail is None:
        results.append(
            DeterministicCheckResult(
                rule_id="GAC-CRYPTO-THRESHOLD",
                authority=Authority.GAC,
                rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                severity="critical",
                rationale=(
                    "Product uses encryption, but symmetric key bit-length or mass-market retail "
                    "eligibility is unspecified (RF-3 ambiguity guard)."
                ),
                remediation=(
                    "Confirm exact symmetric key length (bits) and whether the product satisfies "
                    "Category 5 Part 2 Note 3 mass-market retail criteria."
                ),
                evidence_facts={
                    "uses_encryption": True,
                    "symmetric_key_bits": spec.symmetric_key_bits,
                    "is_mass_market_retail": spec.is_mass_market_retail,
                    "destination_country": dest,
                },
                target_section_ids=["GAC-ECL-5-2", "5-2.A.2", "GAC-GEP-41", "GAC-GEP-45"],
            )
        )
        return results

    if spec.symmetric_key_bits <= 0:
        results.append(
            DeterministicCheckResult(
                rule_id="GAC-CRYPTO-THRESHOLD",
                authority=Authority.GAC,
                rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                severity="critical",
                rationale=(
                    f"Symmetric key length ({spec.symmetric_key_bits} bits) is non-positive "
                    "and invalid; cannot verify ECL 5-2.A.2 control threshold."
                ),
                remediation=(
                    "Confirm a valid positive symmetric key length (bits) in the technical "
                    "specification."
                ),
                evidence_facts={
                    "uses_encryption": True,
                    "symmetric_key_bits": spec.symmetric_key_bits,
                    "is_mass_market_retail": spec.is_mass_market_retail,
                    "destination_country": dest,
                },
                target_section_ids=["GAC-ECL-5-2", "5-2.A.2", "GAC-GEP-41", "GAC-GEP-45"],
            )
        )
        return results

    if spec.symmetric_key_bits <= 56:
        results.append(
            DeterministicCheckResult(
                rule_id="GAC-CRYPTO-THRESHOLD",
                authority=Authority.GAC,
                rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                verdict=VerdictStatus.PASS,
                severity="high",
                rationale=(
                    f"Symmetric key length ({spec.symmetric_key_bits} bits) does not exceed the "
                    "56-bit ECL 5-2.A.2 control threshold."
                ),
                evidence_facts={
                    "uses_encryption": True,
                    "symmetric_key_bits": spec.symmetric_key_bits,
                    "destination_country": dest,
                },
                target_section_ids=["GAC-ECL-5-2", "5-2.A.2"],
            )
        )
        return results

    # Controlled encryption (> 56 symmetric bits)
    if tx.end_user_type in {"military", "government"}:
        results.append(
            DeterministicCheckResult(
                rule_id="GAC-CRYPTO-THRESHOLD",
                authority=Authority.GAC,
                rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                verdict=VerdictStatus.FAIL,
                severity="critical",
                rationale=(
                    f"Controlled encryption ({spec.symmetric_key_bits}-bit) destined for "
                    f"{tx.end_user_type} end-user is excluded from GEP-45/GEP-41 and requires "
                    "an Individual Export Permit."
                ),
                remediation="Apply for an Individual Export Permit with end-use assurances.",
                evidence_facts={
                    "uses_encryption": True,
                    "symmetric_key_bits": spec.symmetric_key_bits,
                    "end_user_type": tx.end_user_type,
                    "destination_country": dest,
                },
                target_section_ids=["GAC-ECL-5-2", "5-2.A.2", "GAC-GEP-45", "GEP-45-Sec-3"],
            )
        )
        return results

    if dest not in eligible_normalized:
        results.append(
            DeterministicCheckResult(
                rule_id="GAC-CRYPTO-THRESHOLD",
                authority=Authority.GAC,
                rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                verdict=VerdictStatus.FAIL,
                severity="critical",
                rationale=(
                    f"Destination {dest!r} is not eligible under General Export Permit No. 45 "
                    f"(GEP-45) for {spec.symmetric_key_bits}-bit controlled encryption."
                ),
                remediation=(
                    "Obtain an Individual Export Permit from Global Affairs Canada before export."
                ),
                evidence_facts={
                    "uses_encryption": True,
                    "symmetric_key_bits": spec.symmetric_key_bits,
                    "destination_country": dest,
                    "gep45_eligible": False,
                },
                target_section_ids=["GAC-GEP-45", "GEP-45-Sec-3", "GAC-ECL-5-2"],
            )
        )
        return results

    if tx.end_user_type == "unknown":
        results.append(
            DeterministicCheckResult(
                rule_id="GAC-CRYPTO-THRESHOLD",
                authority=Authority.GAC,
                rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
                verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                severity="critical",
                rationale=(
                    f"Controlled {spec.symmetric_key_bits}-bit encryption is exported to {dest}, "
                    "but end-user type is 'unknown' and non-military/non-government status "
                    "cannot be verified."
                ),
                remediation=(
                    "Obtain a signed End-User Statement confirming commercial/consumer use."
                ),
                evidence_facts={
                    "uses_encryption": True,
                    "symmetric_key_bits": spec.symmetric_key_bits,
                    "end_user_type": tx.end_user_type,
                    "destination_country": dest,
                },
                target_section_ids=["GAC-GEP-45", "GEP-45-Sec-3", "GAC-ECL-5-2"],
            )
        )
        return results

    results.append(
        DeterministicCheckResult(
            rule_id="GAC-CRYPTO-THRESHOLD",
            authority=Authority.GAC,
            rule_title="GAC ECL 5-2.A.2 Encryption Threshold & GEP-45 Eligibility",
            verdict=VerdictStatus.PASS,
            severity="high",
            rationale=(
                f"Controlled {spec.symmetric_key_bits}-bit encryption to GEP-45 eligible "
                f"destination {dest!r} for {tx.end_user_type} end-use qualifies under "
                "GEP-45/GEP-41."
            ),
            evidence_facts={
                "uses_encryption": True,
                "symmetric_key_bits": spec.symmetric_key_bits,
                "is_mass_market_retail": spec.is_mass_market_retail,
                "end_user_type": tx.end_user_type,
                "destination_country": dest,
                "gep45_eligible": True,
            },
            target_section_ids=["GAC-GEP-45", "GEP-45-Sec-3", "GAC-GEP-41", "5-2.A.2"],
        )
    )
    return results
