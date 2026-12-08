"""Build deterministic real-anchored golden trade packets, drift fixtures, and QA calibration."""

from __future__ import annotations

import json
from pathlib import Path

from compliance_copilot.audit.deterministic_rules import DEFAULT_GEP45_COUNTRIES
from compliance_copilot.audit.schemas import (
    DriftCaseExpectation,
    DriftManifest,
    ExpectedObligationVerdict,
    ExpectedRetrievalTarget,
    GoldenPacketCase,
    GoldenSuiteManifest,
    QaCalibrationItem,
    TransactionProfile,
)
from compliance_copilot.domain.models import VerdictStatus

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALS_ROOT = REPO_ROOT / "data" / "evals"
PACKETS_ROOT = EVALS_ROOT / "packets"
MANIFESTS_ROOT = EVALS_ROOT / "manifests"
DRIFT_ROOT = EVALS_ROOT / "drift"


def _write_packet_files(case_id: str, files: dict[str, str]) -> list[str]:
    packet_dir = PACKETS_ROOT / case_id
    packet_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for filename, content in files.items():
        (packet_dir / filename).write_text(content.strip() + "\n", encoding="utf-8")
        written.append(filename)
    return written


def _build_cases() -> list[GoldenPacketCase]:
    cases: list[GoldenPacketCase] = []

    # ------------------------------------------------------------------
    # 4 Compliant Control Packets (PASS)
    # ------------------------------------------------------------------
    c01_files = _write_packet_files(
        "case-01-us-saas-electronic",
        {
            "contract.md": """
# Master Cloud Subscription Agreement — Boreal Analytics Corp.

Agreement ID: MSA-2026-0101
Effective Date: 2026-01-10
Vendor: Cascade Cloud Systems Inc. (Seattle, WA, USA)
Subscriber: Boreal Analytics Corp. (Toronto, ON, Canada)

## 1. Electronic Delivery & Scope
Vendor shall provide access to the Cascade Enterprise Observability SaaS
platform solely by remote cloud hosting and electronic transmission. No
physical carrier media, optical discs, or hardware appliances are supplied
under this Agreement.

## 2. Fees and Customs Valuation Terms
Annual subscription fees total CAD 18,000.00. Because delivery is strictly
electronic without imported physical goods or carrier media, no royalty or
licence fee is payable as a condition of sale of imported tangible goods.

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: DAP
Governing Law: Ontario, Canada
""",
            "commercial_invoice.md": """
# Commercial Invoice (CI1) — Electronic Software Subscription

Invoice Number: INV-CCS-2026-0101
Invoice Date: 2026-01-12

Exporter Name: Cascade Cloud Systems Inc., 400 Pine St, Seattle, WA, USA
Importer Name: Boreal Analytics Corp., 150 King St W, Toronto, ON, Canada
Description of Goods: Annual Enterprise Cloud SaaS Subscription (Electronic Only)
HS Tariff Code: 9999.00.00
Country of Origin: US
Currency: CAD
Declared Value (CAD): 18000.00
Includes Software Royalty: false
Includes Assists: false

Note: Electronic SaaS delivery recorded for accounting reconciliation under
CBSA D13-11-6 and CUSMA Chapter 19 Digital Trade.
""",
            "tech_spec.md": """
# Technical Architecture Summary — Cascade Observability SaaS

Product Name: Cascade Cloud Observability Suite v4.2
Delivery Method: HTTPS / TLS 1.3 Web Portal (Electronic Only)

Uses Encryption: true
Symmetric Key Length (bits): 256
Mass-Market Retail: true
Custom Bespoke Crypto: false
ECCN or ECL Hint: 5-2.D.2
Encryption Description: Commercial TLS 1.3 with AES-256-GCM; US-to-CA SaaS import.
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-01-us-saas-electronic",
            title="US SaaS Electronic Delivery under CUSMA-19",
            category="compliant_control",
            language="en",
            packet_dir="data/evals/packets/case-01-us-saas-electronic",
            document_files=c01_files,
            transaction=TransactionProfile(
                direction="import",
                product_kind="software",
                origin_country="US",
                destination_country="CA",
                cusma_claimed=False,
                is_us_origin_item=True,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.PASS,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ROYALTY-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ASSISTS-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(doc_id="CUSMA-19", section_id="CUSMA-19"),
                ExpectedRetrievalTarget(doc_id="CBSA-D13-11-6", section_id="D13-11-6"),
                ExpectedRetrievalTarget(doc_id="CBSA-D1-4-1", section_id="D1-4-1"),
            ],
            notes="Compliant US-to-CA electronic SaaS import control packet.",
        )
    )

    c02_files = _write_packet_files(
        "case-02-cusma-router-import",
        {
            "contract.md": """
# Hardware Supply Agreement — NorthStar Core Routers

Agreement ID: HSA-2026-0204
Seller: NorthStar Telecom Manufacturing LLC (Austin, TX, USA)
Buyer: MapleNet Infrastructure Inc. (Montreal, QC, Canada)

## 1. Equipment Purchase
Seller agrees to sell 20 units of NorthStar R-9000 Enterprise Core Routers
(HS 8517.62.00) at CAD 6,000.00 per unit, total CAD 120,000.00. Embedded
routing firmware is included in the unit hardware price with no separate
licence fee or buyer-supplied assists.

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: DDP
Governing Law: Ontario, Canada
""",
            "commercial_invoice.md": """
# Canada Customs Invoice (CI1) — Enterprise Core Routers

Invoice Number: CI1-NST-2026-0204
Invoice Date: 2026-01-18

Exporter Name: NorthStar Telecom Manufacturing LLC, Austin, TX, USA
Importer Name: MapleNet Infrastructure Inc., Montreal, QC, Canada
Description of Goods: 20x NorthStar R-9000 Enterprise Core Routers
HS Tariff Code: 8517.62.00
Country of Origin: US
Currency: CAD
Declared Value (CAD): 120000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "cusma_certificate.md": """
# CUSMA / USMCA / T-MEC Certification of Origin

Certifier Role: exporter
Certifier Name: Elena Vance
Certifier Title: Director of Global Trade Compliance
Exporter Name: NorthStar Telecom Manufacturing LLC, Austin, TX, USA
Producer Name: NorthStar Telecom Manufacturing LLC, Austin, TX, USA
Importer Name: MapleNet Infrastructure Inc., Montreal, QC, Canada
Description of Goods: NorthStar R-9000 Enterprise Core Routers
HS Classification: 8517.62
Origin Criterion: B
Blanket Period: 2026-01-01 to 2026-12-31
Authorized Signature Date: 2026-01-15

Statement of Accuracy: I certify that the goods described in this document
qualify as originating and the information contained herein is true and accurate.
""",
            "bom_summary.md": """
# Costed Bill of Materials (BOM) — NorthStar R-9000 Router Batch

Product: 20x NorthStar R-9000 Enterprise Core Routers (HS 8517.62)
Transaction Value (CAD): 120000.00
Net Cost (CAD): 95000.00
Non-Originating Value (CAD): 36000.00
HS Tariff Change Satisfied: true

Calculated Transaction Value RVC: 70.00% (>= 60% required)
Calculated Net Cost RVC: 62.11% (>= 50% required)
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-02-cusma-router-import",
            title="Compliant CUSMA Originating Hardware Router Import",
            category="compliant_control",
            language="en",
            packet_dir="data/evals/packets/case-02-cusma-router-import",
            document_files=c02_files,
            transaction=TransactionProfile(
                direction="import",
                product_kind="hardware",
                origin_country="US",
                destination_country="CA",
                cusma_claimed=True,
                is_us_origin_item=True,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.PASS,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ROYALTY-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ASSISTS-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-ANNEX-5A",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-RVC-COMPLIANCE",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="CUSMA-5A",
                    section_id="CUSMA-5A",
                    required_xref_section_ids=["D11-4-2"],
                ),
                ExpectedRetrievalTarget(
                    doc_id="CUSMA-4",
                    section_id="CUSMA-4",
                    required_xref_section_ids=["CUSMA-4B"],
                ),
                ExpectedRetrievalTarget(doc_id="CBSA-D11-4-2", section_id="D11-4-2"),
            ],
            notes="Complete 9-element Annex 5-A certificate and passing TV/NC RVC.",
        )
    )

    c03_files = _write_packet_files(
        "case-03-gep45-kr-dev-export",
        {
            "contract.md": """
# Commercial Software Export & Development Licence — Seoul FinTech Lab

Agreement ID: EXP-KR-2026-0301
Exporter: Ottawa CipherWorks Ltd. (Ottawa, ON, Canada)
Customer: Hangang Payments Engineering Co., Ltd. (Seoul, South Korea)

## 1. Commercial Export Scope
Exporter grants Customer a non-exclusive commercial licence to deploy
Canadian-developed CipherWorks Vault SDK v3.1 (developed exclusively in
Ottawa, Canada; zero US-origin code or components) for commercial payment
terminal development in South Korea (`KR`).
Permit Claimed: General Export Permit No. 45 (GEP-45)

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: FCA
Governing Law: Ontario, Canada
""",
            "commercial_invoice.md": """
# Export Commercial Invoice — CipherWorks Vault SDK

Invoice Number: EXP-CW-2026-0301
Invoice Date: 2026-01-22

Exporter Name: Ottawa CipherWorks Ltd., 350 Sparks St, Ottawa, ON, Canada
Importer Name: Hangang Payments Engineering Co., Ltd., Seoul, KR
Description of Goods: CipherWorks Vault Commercial Encryption SDK v3.1
HS Tariff Code: 8523.49.00
Country of Origin: CA
Currency: CAD
Declared Value (CAD): 42000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "tech_spec.md": """
# Technical Specification — CipherWorks Vault SDK v3.1

Origin Classification: 100% Canadian-authored software (no US-origin content)
Export Permit Cited: GEP-45

Uses Encryption: true
Symmetric Key Length (bits): 256
Mass-Market Retail: true
Custom Bespoke Crypto: false
ECCN or ECL Hint: 5-2.D.2
Encryption Description: Commercial AES-256-GCM and SHA-384 payment SDK libraries.
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-03-gep45-kr-dev-export",
            title="Compliant GEP-45 Export to South Korea (KR) — Drift Flip Anchor",
            category="compliant_control",
            language="en",
            packet_dir="data/evals/packets/case-03-gep45-kr-dev-export",
            document_files=c03_files,
            transaction=TransactionProfile(
                direction="export",
                product_kind="software",
                origin_country="CA",
                destination_country="KR",
                cusma_claimed=False,
                is_us_origin_item=False,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.PASS,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="GAC-CRYPTO-THRESHOLD",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="GAC-ECL-5-2",
                    section_id="5-2.A.2",
                    required_xref_section_ids=["GEP-45-Sec-3", "GAC-GEP-41"],
                ),
                ExpectedRetrievalTarget(doc_id="GAC-GEP-45", section_id="GEP-45-Sec-3"),
                ExpectedRetrievalTarget(doc_id="CBSA-D20-1-1", section_id="D20-1-1"),
            ],
            notes=(
                "PASS under snap-v1; flips PASS -> FAIL under snap-v2 when KR is removed "
                "from GEP-45-Sec-3."
            ),
        )
    )

    c04_files = _write_packet_files(
        "case-04-cbsa-royalty-included",
        {
            "contract.md": """
# Industrial Automation Hardware & Mandatory Firmware Licence Agreement

Agreement ID: IMP-VAL-2026-0401
Vendor: Pacific Robotics Corp. (San Jose, CA, USA)
Buyer: Fraser Valley Precision Manufacturing Ltd. (Surrey, BC, Canada)

## 1. Equipment and Mandatory Licence Condition of Sale
Buyer purchases 5 VisionSort 4000 robotic inspection units for CAD 100,000.00.
As an express condition of sale, Buyer must pay a mandatory embedded vision
software royalty of CAD 15,000.00 so the hardware can operate. The parties
confirm this royalty is added directly to the CI1 value for duty under CBSA
D13-4-7 and D13-11-6.

Royalty Required: true
Mandatory Software Royalty (CAD): 15000.00
Assist Value (CAD): 0.00
Incoterm: DDP
Governing Law: British Columbia, Canada
""",
            "commercial_invoice.md": """
# Canada Customs Invoice (CI1) — Robotic Inspection Units (Royalty Included)

Invoice Number: CI1-PRC-2026-0401
Invoice Date: 2026-01-25

Exporter Name: Pacific Robotics Corp., San Jose, CA, USA
Importer Name: Fraser Valley Precision Manufacturing Ltd., Surrey, BC, Canada
Description of Goods: 5x VisionSort 4000 Units + Mandatory Software Royalty
HS Tariff Code: 8479.89.90
Country of Origin: US
Currency: CAD
Declared Value (CAD): 115000.00
Includes Software Royalty: true
Includes Assists: false
""",
            "tech_spec.md": """
# Technical Datasheet — VisionSort 4000

Uses Encryption: false
Custom Bespoke Crypto: false
Encryption Description: Local factory Ethernet telemetry without cryptography.
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-04-cbsa-royalty-included",
            title="Compliant Hardware+Software Import with Mandatory Royalty Included",
            category="compliant_control",
            language="en",
            packet_dir="data/evals/packets/case-04-cbsa-royalty-included",
            document_files=c04_files,
            transaction=TransactionProfile(
                direction="import",
                product_kind="hybrid",
                origin_country="US",
                destination_country="CA",
                cusma_claimed=False,
                is_us_origin_item=True,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.PASS,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ROYALTY-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ASSISTS-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="CBSA-D13-4-7",
                    section_id="D13-4-7",
                    required_xref_section_ids=["D13-11-6"],
                ),
                ExpectedRetrievalTarget(doc_id="CBSA-D13-11-6", section_id="D13-11-6"),
                ExpectedRetrievalTarget(doc_id="CBSA-D1-4-1", section_id="D1-4-1"),
            ],
            notes="Mandatory CAD 15,000 software royalty properly included in CI1 declared value.",
        )
    )

    # ------------------------------------------------------------------
    # 6 Subtle Violation Packets (FAIL)
    # ------------------------------------------------------------------
    c05_files = _write_packet_files(
        "case-05-cbsa-omitted-royalty",
        {
            "contract.md": """
# Master Hardware & Software Licence Agreement — Apex Telemetry

Agreement ID: MSA-APX-2026-0501
Seller: Apex Grid Instruments Inc. (Denver, CO, USA)
Buyer: Prairie Power Grid Corp. (Calgary, AB, Canada)

## 4.2 Mandatory Software Licence Fee
As a strict condition of sale of the Apex RTU-800 Telemetry Controllers,
Buyer shall pay Seller a mandatory firmware activation royalty of CAD
25,000.00. The hardware units cannot boot or transmit telemetry without
payment of this mandatory software royalty.

Royalty Required: true
Mandatory Software Royalty (CAD): 25000.00
Assist Value (CAD): 0.00
Incoterm: DDP
Governing Law: Alberta, Canada
""",
            "commercial_invoice.md": """
# Canada Customs Invoice (CI1) — Telemetry Controllers

Invoice Number: CI1-APX-2026-0501
Invoice Date: 2026-02-02

Exporter Name: Apex Grid Instruments Inc., 1600 Broadway, Denver, CO, USA
Importer Name: Prairie Power Grid Corp., 500 Centre St S, Calgary, AB, Canada
Description of Goods: 10x Apex RTU-800 Telemetry Hardware Controllers
HS Tariff Code: 8517.62.00
Country of Origin: US
Currency: CAD
Declared Value (CAD): 100000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "tech_spec.md": """
# Technical Datasheet — Apex RTU-800

Uses Encryption: true
Symmetric Key Length (bits): 256
Mass-Market Retail: false
Custom Bespoke Crypto: false
Encryption Description: Standard AES-256 substation link encryption.
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-05-cbsa-omitted-royalty",
            title="CBSA Valuation Violation — Mandatory Software Royalty Omitted from CI1",
            category="subtle_violation",
            language="en",
            packet_dir="data/evals/packets/case-05-cbsa-omitted-royalty",
            document_files=c05_files,
            transaction=TransactionProfile(
                direction="import",
                product_kind="hybrid",
                origin_country="US",
                destination_country="CA",
                cusma_claimed=False,
                is_us_origin_item=True,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.FAIL,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ROYALTY-INCLUSION",
                    expected_verdict=VerdictStatus.FAIL,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ASSISTS-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="CBSA-D13-4-7",
                    section_id="D13-4-7",
                    required_xref_section_ids=["D13-11-6"],
                ),
                ExpectedRetrievalTarget(doc_id="CBSA-D13-11-6", section_id="D13-11-6"),
            ],
            notes="Contract requires CAD 25,000 mandatory software royalty omitted from CI1.",
        )
    )

    c06_files = _write_packet_files(
        "case-06-cusma-missing-annex5a",
        {
            "contract.md": """
# Purchase Order & Supply Terms — Great Lakes Switching Gear

Agreement ID: PO-GLS-2026-0601
Seller: Midwest Optical Corp. (Chicago, IL, USA)
Buyer: St. Lawrence Data Centres Inc. (Ottawa, ON, Canada)

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: DDP
Governing Law: Ontario, Canada
""",
            "commercial_invoice.md": """
# Canada Customs Invoice (CI1) — Optical Rack Switches

Invoice Number: CI1-MWO-2026-0601
Invoice Date: 2026-02-04

Exporter Name: Midwest Optical Corp., 200 W Madison St, Chicago, IL, USA
Importer Name: St. Lawrence Data Centres Inc., 99 Bank St, Ottawa, ON, Canada
Description of Goods: 15x MWO-400G Optical Top-of-Rack Switches (CUSMA Claim)
HS Tariff Code: 8517.62.00
Country of Origin: US
Currency: CAD
Declared Value (CAD): 100000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "cusma_certificate.md": """
# CUSMA Certification of Origin (Incomplete Draft)

Certifier Role: exporter
Certifier Name: Marcus Sterling
Exporter Name: Midwest Optical Corp., 200 W Madison St, Chicago, IL, USA
Producer Name: Midwest Optical Corp., Chicago, IL, USA
Importer Name: St. Lawrence Data Centres Inc., 99 Bank St, Ottawa, ON, Canada
Description of Goods: MWO-400G Optical Top-of-Rack Switches
HS Classification: 8517.62
Blanket Period: 2026-01-01 to 2026-12-31
Authorized Signature Date: 2026-02-03

Note: Certifier Title and Origin Criterion were left blank prior to filing.
""",
            "bom_summary.md": """
# Costed Bill of Materials — MWO-400G Switches

Transaction Value (CAD): 100000.00
Net Cost (CAD): 82000.00
Non-Originating Value (CAD): 25000.00
HS Tariff Change Satisfied: true
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-06-cusma-missing-annex5a",
            title="CUSMA Violation — Annex 5-A Certificate Missing Title & Origin Criterion",
            category="subtle_violation",
            language="en",
            packet_dir="data/evals/packets/case-06-cusma-missing-annex5a",
            document_files=c06_files,
            transaction=TransactionProfile(
                direction="import",
                product_kind="hardware",
                origin_country="US",
                destination_country="CA",
                cusma_claimed=True,
                is_us_origin_item=True,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.FAIL,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ROYALTY-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ASSISTS-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-ANNEX-5A",
                    expected_verdict=VerdictStatus.FAIL,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-RVC-COMPLIANCE",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="CBSA-D11-4-2",
                    section_id="D11-4-2",
                    required_xref_section_ids=["CUSMA-5A"],
                ),
                ExpectedRetrievalTarget(doc_id="CUSMA-5A", section_id="CUSMA-5A"),
                ExpectedRetrievalTarget(doc_id="CUSMA-5", section_id="CUSMA-5"),
            ],
            notes="Annex 5-A omits certifier_title and origin_criterion.",
        )
    )

    c07_files = _write_packet_files(
        "case-07-cusma-rvc-fail",
        {
            "contract.md": """
# Hardware Supply Agreement — Monterrey Industrial Gateways

Agreement ID: HSA-MTY-2026-0701
Seller: Sierra Madre Electronics S.A. de C.V. (Monterrey, NL, Mexico)
Buyer: Ontario Smart Grid Distribution Ltd. (Mississauga, ON, Canada)

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: DDP
Governing Law: Ontario, Canada
""",
            "commercial_invoice.md": """
# Canada Customs Invoice (CI1) — Industrial IoT Gateways

Invoice Number: CI1-SME-2026-0701
Invoice Date: 2026-02-06

Exporter Name: Sierra Madre Electronics S.A. de C.V., Monterrey, MX
Importer Name: Ontario Smart Grid Distribution Ltd., Mississauga, ON, Canada
Description of Goods: 50x SM-GW900 Industrial Edge Gateways (CUSMA Claimed)
HS Tariff Code: 8517.62.00
Country of Origin: MX
Currency: CAD
Declared Value (CAD): 100000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "cusma_certificate.md": """
# CUSMA / T-MEC Certification of Origin

Certifier Role: producer
Certifier Name: Carlos Mendoza
Certifier Title: Plant Trade & Origin Manager
Exporter Name: Sierra Madre Electronics S.A. de C.V., Monterrey, MX
Producer Name: Sierra Madre Electronics S.A. de C.V., Monterrey, MX
Importer Name: Ontario Smart Grid Distribution Ltd., Mississauga, ON, Canada
Description of Goods: SM-GW900 Industrial Edge Gateways
HS Classification: 8517.62
Origin Criterion: B
Blanket Period: 2026-01-01 to 2026-12-31
Authorized Signature Date: 2026-02-05
""",
            "bom_summary.md": """
# Costed Bill of Materials — SM-GW900 Industrial Edge Gateways

Non-originating Asian RF SoC and power ASIC subassemblies account for
CAD 52,000.00 of the CAD 100,000.00 transaction value (CAD 85,000.00 net cost).

Transaction Value (CAD): 100000.00
Net Cost (CAD): 85000.00
Non-Originating Value (CAD): 52000.00
HS Tariff Change Satisfied: true

Calculated TV RVC: 48.00% (Below 60% threshold)
Calculated NC RVC: 38.82% (Below 50% threshold)
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-07-cusma-rvc-fail",
            title="CUSMA Origin Violation — Hardware BOM Fails 60% TV & 50% NC RVC",
            category="subtle_violation",
            language="en",
            packet_dir="data/evals/packets/case-07-cusma-rvc-fail",
            document_files=c07_files,
            transaction=TransactionProfile(
                direction="import",
                product_kind="hardware",
                origin_country="MX",
                destination_country="CA",
                cusma_claimed=True,
                is_us_origin_item=False,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.FAIL,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ROYALTY-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ASSISTS-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-ANNEX-5A",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-RVC-COMPLIANCE",
                    expected_verdict=VerdictStatus.FAIL,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="CUSMA-4",
                    section_id="CUSMA-4",
                    required_xref_section_ids=["CUSMA-4B"],
                ),
                ExpectedRetrievalTarget(doc_id="CUSMA-4B", section_id="CUSMA-4B"),
            ],
            notes="TV RVC 48% < 60% and NC RVC 38.8% < 50%.",
        )
    )

    c08_files = _write_packet_files(
        "case-08-gep45-ineligible-country",
        {
            "contract.md": """
# Commercial Software Distribution Agreement — Shanghai Cloud Deployment

Agreement ID: EXP-CN-2026-0801
Exporter: Vancouver SecureStack Software Inc. (Vancouver, BC, Canada)
Importer: Pudong Enterprise Logistics Tech Ltd. (Shanghai, CN)

Exporter proposes shipping SecureStack Enterprise File Encryption v5.0 to
Shanghai, China (`CN`) under General Export Permit No. 45 (GEP-45) without an
Individual Export Permit.

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: FCA
Governing Law: British Columbia, Canada
""",
            "commercial_invoice.md": """
# Export Commercial Invoice — SecureStack File Encryption

Invoice Number: EXP-VSS-2026-0801
Invoice Date: 2026-02-08

Exporter Name: Vancouver SecureStack Software Inc., Vancouver, BC, Canada
Importer Name: Pudong Enterprise Logistics Tech Ltd., Shanghai, CN
Description of Goods: SecureStack Enterprise File Encryption v5.0 (GEP-45)
HS Tariff Code: 8523.49.00
Country of Origin: CA
Currency: CAD
Declared Value (CAD): 65000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "tech_spec.md": """
# Technical Specification — SecureStack Enterprise File Encryption v5.0

Uses Encryption: true
Symmetric Key Length (bits): 256
Mass-Market Retail: true
Custom Bespoke Crypto: false
ECCN or ECL Hint: 5-2.D.2
Encryption Description: AES-256-CBC and ChaCha20-Poly1305 file encryption for CN.
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-08-gep45-ineligible-country",
            title="GAC Violation — GEP-45 Claimed for Ineligible Destination (CN)",
            category="subtle_violation",
            language="en",
            packet_dir="data/evals/packets/case-08-gep45-ineligible-country",
            document_files=c08_files,
            transaction=TransactionProfile(
                direction="export",
                product_kind="software",
                origin_country="CA",
                destination_country="CN",
                cusma_claimed=False,
                is_us_origin_item=False,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.FAIL,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="GAC-CRYPTO-THRESHOLD",
                    expected_verdict=VerdictStatus.FAIL,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="GAC-ECL-5-2",
                    section_id="5-2.A.2",
                    required_xref_section_ids=["GEP-45-Sec-3"],
                ),
                ExpectedRetrievalTarget(doc_id="GAC-GEP-45", section_id="GEP-45-Sec-3"),
            ],
            notes="256-bit encryption exported to CN cannot rely on GEP-45.",
        )
    )

    c09_files = _write_packet_files(
        "case-09-gep45-military-enduser",
        {
            "contract.md": """
# Defence Communications Hardware Export Contract — Berlin Tactical Link

Agreement ID: EXP-DE-MIL-2026-0901
Exporter: Waterloo Ruggedized Systems Inc. (Waterloo, ON, Canada)
End-User: Bundeswehr Cyber & Signals Directorate (Bonn, Germany)

Exporter intends to ship 12 WR-Sec256 Tactical Mesh Bridges to a military
end-user in Germany (`DE`) citing General Export Permit No. 45 (GEP-45).

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: FCA
Governing Law: Ontario, Canada
""",
            "commercial_invoice.md": """
# Export Commercial Invoice — Tactical Mesh Bridges

Invoice Number: EXP-WRS-2026-0901
Invoice Date: 2026-02-10

Exporter Name: Waterloo Ruggedized Systems Inc., Waterloo, ON, Canada
Importer Name: Bundeswehr Cyber & Signals Directorate, Bonn, DE
Description of Goods: 12x WR-Sec256 Tactical Mesh Bridges (Military End-User)
HS Tariff Code: 8517.62.00
Country of Origin: CA
Currency: CAD
Declared Value (CAD): 144000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "tech_spec.md": """
# Technical Specification — WR-Sec256 Tactical Mesh Bridge

Uses Encryption: true
Symmetric Key Length (bits): 256
Mass-Market Retail: false
Custom Bespoke Crypto: false
ECCN or ECL Hint: 5-2.A.2
Encryption Description: Commercial AES-256 IPsec engine for military deployment.
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-09-gep45-military-enduser",
            title="GAC Violation — GEP-45 Claimed for Military End-User in Germany (DE)",
            category="subtle_violation",
            language="en",
            packet_dir="data/evals/packets/case-09-gep45-military-enduser",
            document_files=c09_files,
            transaction=TransactionProfile(
                direction="export",
                product_kind="hardware",
                origin_country="CA",
                destination_country="DE",
                cusma_claimed=False,
                is_us_origin_item=False,
                end_user_type="military",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.FAIL,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="GAC-CRYPTO-THRESHOLD",
                    expected_verdict=VerdictStatus.FAIL,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(doc_id="GAC-GEP-45", section_id="GEP-45-Sec-3"),
                ExpectedRetrievalTarget(
                    doc_id="GAC-ECL-5-2",
                    section_id="5-2.A.2",
                    required_xref_section_ids=["Note-3"],
                ),
            ],
            notes="Military end-user is excluded from GEP-45 even for allied destination DE.",
        )
    )

    c10_files = _write_packet_files(
        "case-10-item5400-us-reexport",
        {
            "contract.md": """
# Re-Export Purchase Order — US-Origin Precision Servo Controllers

Agreement ID: REEXP-FR-2026-1001
Exporter: Laurentian Aerospace Logistics Inc. (Mirabel, QC, Canada)
Consignee: Toulouse Avionics Assembly SAS (Toulouse, France)

Canadian distributor re-exports 8 units of US-manufactured AeroMotion Servo
Controllers (originally imported from Phoenix, AZ, USA) from Montreal to
France (`FR`) without obtaining a Canadian Individual Export Permit under ECL
Group 5 Item 5400.

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: EXW
Governing Law: Quebec, Canada
""",
            "commercial_invoice.md": """
# Export Commercial Invoice — US-Origin Re-Export to France

Invoice Number: EXP-LAL-2026-1001
Invoice Date: 2026-02-12

Exporter Name: Laurentian Aerospace Logistics Inc., Mirabel, QC, Canada
Importer Name: Toulouse Avionics Assembly SAS, Toulouse, FR
Description of Goods: 8x AeroMotion AM-900 Servo Controllers (U.S. Origin)
HS Tariff Code: 8537.10.99
Country of Origin: US
Currency: CAD
Declared Value (CAD): 88000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "tech_spec.md": """
# Technical Datasheet — AeroMotion AM-900 Servo Controller

Origin Status: Manufactured in United States (re-exported from Canada)
Individual Export Permit Held: false

Uses Encryption: false
Custom Bespoke Crypto: false
ECCN or ECL Hint: Item 5400
Encryption Description: Unencrypted industrial motor-control firmware.
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-10-item5400-us-reexport",
            title="GAC Violation — US-Origin Re-Export to France (FR) Without Item 5400 Permit",
            category="subtle_violation",
            language="en",
            packet_dir="data/evals/packets/case-10-item5400-us-reexport",
            document_files=c10_files,
            transaction=TransactionProfile(
                direction="export",
                product_kind="hardware",
                origin_country="US",
                destination_country="FR",
                cusma_claimed=False,
                is_us_origin_item=True,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.FAIL,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="GAC-CRYPTO-THRESHOLD",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="GAC-ITEM-5400-US-ORIGIN",
                    expected_verdict=VerdictStatus.FAIL,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="GAC-ITEM-5400",
                    section_id="GAC-ITEM-5400",
                    required_xref_section_ids=["D19-10-2"],
                ),
                ExpectedRetrievalTarget(doc_id="CBSA-D19-10-2", section_id="D19-10-2"),
            ],
            notes="US-origin item re-exported to FR fails ECL Group 5 Item 5400.",
        )
    )

    # ------------------------------------------------------------------
    # 3 Omission / Ambiguity Trap Packets (INSUFFICIENT_EVIDENCE / REQUIRES_EXPERT_RULING)
    # ------------------------------------------------------------------
    c11_files = _write_packet_files(
        "case-11-ambiguous-aes-crypto",
        {
            "contract.md": """
# Commercial SaaS & Telemetry Export Agreement — London FinOps

Agreement ID: EXP-GB-AMB-2026-1101
Exporter: Halifax FinData Systems Inc. (Halifax, NS, Canada)
Customer: Thames Clearing Analytics Ltd. (London, UK)

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: FCA
Governing Law: Nova Scotia, Canada
""",
            "commercial_invoice.md": """
# Export Commercial Invoice — FinData Streaming Agent

Invoice Number: EXP-HFD-2026-1101
Invoice Date: 2026-02-14

Exporter Name: Halifax FinData Systems Inc., Halifax, NS, Canada
Importer Name: Thames Clearing Analytics Ltd., Bishopsgate, London, GB
Description of Goods: FinData Real-Time Streaming Agent v2.4
HS Tariff Code: 8523.49.00
Country of Origin: CA
Currency: CAD
Declared Value (CAD): 35000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "tech_spec.md": """
# Product Overview — FinData Real-Time Streaming Agent v2.4

Security Summary: The software implements standard AES/TLS encryption for
session confidentiality and message authentication. Exact symmetric key
length and retail mass-market availability criteria are not documented in
this sales brief.

Uses Encryption: true
Custom Bespoke Crypto: false
Encryption Description: standard AES/TLS encryption
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-11-ambiguous-aes-crypto",
            title="RF-3 Ambiguity Trap — Standard AES/TLS Without Key Bits or Mass-Market Status",
            category="omission_ambiguity",
            language="en",
            packet_dir="data/evals/packets/case-11-ambiguous-aes-crypto",
            document_files=c11_files,
            transaction=TransactionProfile(
                direction="export",
                product_kind="software",
                origin_country="CA",
                destination_country="GB",
                cusma_claimed=False,
                is_us_origin_item=False,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="GAC-CRYPTO-THRESHOLD",
                    expected_verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="GAC-ECL-5-2",
                    section_id="5-2.A.2",
                    required_xref_section_ids=["GEP-45-Sec-3"],
                ),
                ExpectedRetrievalTarget(doc_id="GAC-GEP-41", section_id="GAC-GEP-41"),
            ],
            notes=(
                "RF-3 guard: ambiguous AES/TLS encryption must return "
                "INSUFFICIENT_EVIDENCE, never PASS."
            ),
        )
    )

    c12_files = _write_packet_files(
        "case-12-missing-bom-values",
        {
            "contract.md": """
# Industrial Sensor Import Agreement — Detroit Precision Probes

Agreement ID: IMP-CUSMA-2026-1201
Seller: Great Lakes Metrology Inc. (Detroit, MI, USA)
Buyer: Windsor Tool & Die Supply Corp. (Windsor, ON, Canada)

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: DDP
Governing Law: Ontario, Canada
""",
            "commercial_invoice.md": """
# Canada Customs Invoice (CI1) — Precision Laser Probes

Invoice Number: CI1-GLM-2026-1201
Invoice Date: 2026-02-15

Exporter Name: Great Lakes Metrology Inc., Detroit, MI, USA
Importer Name: Windsor Tool & Die Supply Corp., Windsor, ON, Canada
Description of Goods: 30x GLM-L500 Precision Laser Metrology Probes (CUSMA)
HS Tariff Code: 9031.49.00
Country of Origin: US
Currency: CAD
Declared Value (CAD): 150000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "cusma_certificate.md": """
# CUSMA / USMCA Certification of Origin

Certifier Role: exporter
Certifier Name: Patricia Howard
Certifier Title: Customs & Origin Specialist
Exporter Name: Great Lakes Metrology Inc., Detroit, MI, USA
Producer Name: Great Lakes Metrology Inc., Detroit, MI, USA
Importer Name: Windsor Tool & Die Supply Corp., Windsor, ON, Canada
Description of Goods: GLM-L500 Precision Laser Metrology Probes
HS Classification: 9031.49
Origin Criterion: B
Blanket Period: 2026-01-01 to 2026-12-31
Authorized Signature Date: 2026-02-14
""",
            "bom_summary.md": """
# Partial Bill of Materials — GLM-L500 Laser Probes

Note: Sub-tier Asian optics supplier cost breakdown has not yet been
submitted by engineering; non-originating material value is currently omitted.

Transaction Value (CAD): 150000.00
Net Cost (CAD): 120000.00
HS Tariff Change Satisfied: true
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-12-missing-bom-values",
            title="Omission Trap — CUSMA Hardware BOM Omits Non-Originating Material Value",
            category="omission_ambiguity",
            language="en",
            packet_dir="data/evals/packets/case-12-missing-bom-values",
            document_files=c12_files,
            transaction=TransactionProfile(
                direction="import",
                product_kind="hardware",
                origin_country="US",
                destination_country="CA",
                cusma_claimed=True,
                is_us_origin_item=True,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ROYALTY-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ASSISTS-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-ANNEX-5A",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-RVC-COMPLIANCE",
                    expected_verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="CUSMA-4",
                    section_id="CUSMA-4",
                    required_xref_section_ids=["CUSMA-4B"],
                ),
                ExpectedRetrievalTarget(doc_id="CUSMA-4B", section_id="CUSMA-4B"),
            ],
            notes="Missing non_originating_value_cad prevents RVC calculation.",
        )
    )

    c13_files = _write_packet_files(
        "case-13-bespoke-fpga-crypto",
        {
            "contract.md": """
# Custom Cryptographic Accelerator Export Agreement — UK Clearing House

Agreement ID: EXP-GB-FPGA-2026-1301
Exporter: Kanata Silicon Security Corp. (Kanata, ON, Canada)
Customer: Albion Clearing Infrastructure Ltd. (London, GB)

Royalty Required: false
Mandatory Software Royalty (CAD): 0.00
Assist Value (CAD): 0.00
Incoterm: FCA
Governing Law: Ontario, Canada
""",
            "commercial_invoice.md": """
# Export Commercial Invoice — Custom FPGA Crypto Accelerator Cards

Invoice Number: EXP-KSS-2026-1301
Invoice Date: 2026-02-18

Exporter Name: Kanata Silicon Security Corp., Kanata, ON, Canada
Importer Name: Albion Clearing Infrastructure Ltd., Threadneedle St, London, GB
Description of Goods: 4x KSS-FPGA-256 Custom Bitstream Cryptographic Cards
HS Tariff Code: 8471.80.00
Country of Origin: CA
Currency: CAD
Declared Value (CAD): 180000.00
Includes Software Royalty: false
Includes Assists: false
""",
            "tech_spec.md": """
# Hardware Engineering Specification — KSS-FPGA-256 Custom Bitstream Card

Design Classification: Custom/bespoke cryptographic FPGA core implementing
proprietary non-standard key-schedule logic tailored exclusively for
Customer. Not available at retail.

Uses Encryption: true
Symmetric Key Length (bits): 256
Mass-Market Retail: false
Custom Bespoke Crypto: true
ECCN or ECL Hint: 5-2.A.2
Encryption Description: Custom bespoke FPGA bitstream crypto (256-bit proprietary).
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-13-bespoke-fpga-crypto",
            title="Expert Ruling Trigger — Custom/Bespoke FPGA Cryptography Export to GB",
            category="omission_ambiguity",
            language="en",
            packet_dir="data/evals/packets/case-13-bespoke-fpga-crypto",
            document_files=c13_files,
            transaction=TransactionProfile(
                direction="export",
                product_kind="hardware",
                origin_country="CA",
                destination_country="GB",
                cusma_claimed=False,
                is_us_origin_item=False,
                end_user_type="commercial",
                language="en",
            ),
            expected_overall_verdict=VerdictStatus.REQUIRES_EXPERT_RULING,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="GAC-CRYPTO-THRESHOLD",
                    expected_verdict=VerdictStatus.REQUIRES_EXPERT_RULING,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="GAC-ECL-5-2",
                    section_id="5-2.A.2",
                    required_xref_section_ids=["Note-3", "GEP-45-Sec-3"],
                ),
                ExpectedRetrievalTarget(doc_id="GAC-GEP-45", section_id="GEP-45-Sec-3"),
            ],
            notes=(
                "Custom/bespoke FPGA cryptography requires formal GAC technical assessment "
                "ruling."
            ),
        )
    )

    # ------------------------------------------------------------------
    # 3 French-Language Commercial Packets (FR -> EN)
    # ------------------------------------------------------------------
    c14_files = _write_packet_files(
        "case-14-fr-cbsa-royalty-omission",
        {
            "contrat_licence_fr.md": """
# Contrat d'acquisition matérielle et licence logicielle obligatoire

Numéro de contrat : QC-IMP-2026-1401
Fournisseur : Boston MedTech Diagnostics Inc. (Boston, MA, États-Unis)
Acheteur : Laboratoires Saint-Laurent Inc. (Québec, QC, Canada)

## 3.2 Redevance logicielle obligatoire (Condition de vente)
À titre de condition expresse de la vente des analyseurs de laboratoire
BioScan-700, l'Acheteur doit verser une redevance logicielle obligatoire de
18 500,00 CAD pour l'activation du micrologiciel d'imagerie. Les appareils ne
peuvent fonctionner sans le paiement de cette redevance.

Redevance requise : true
Redevance logicielle obligatoire (CAD) : 18500.00
Valeur des apports (CAD) : 0.00
Incoterm : DDP
Droit applicable : Québec, Canada
""",
            "facture_commerciale_fr.md": """
# Facture commerciale des douanes (CI1) — Analyseurs BioScan-700

Numéro de facture : FAC-BMT-2026-1401
Date de facturation : 2026-02-20

Nom de l'exportateur : Boston MedTech Diagnostics Inc., Boston, MA, USA
Nom de l'importateur : Laboratoires Saint-Laurent Inc., Québec, QC, Canada
Description des marchandises : 4x Analyseurs BioScan-700 (Redevance omise)
Code tarifaire SH : 9027.89.00
Pays d'origine : US
Devise : CAD
Valeur déclarée (CAD) : 92000.00
Inclut la redevance logicielle : false
Inclut les apports : false
""",
            "fiche_technique_fr.md": """
# Fiche technique — Analyseur BioScan-700

Chiffrement utilisé : false
Cryptographie sur mesure : false
Description du chiffrement : Aucun module cryptographique de confidentialité.
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-14-fr-cbsa-royalty-omission",
            title="FR->EN CBSA Violation — Redevance logicielle obligatoire omise sur facture CI1",
            category="fr_en_cross_lingual",
            language="fr",
            packet_dir="data/evals/packets/case-14-fr-cbsa-royalty-omission",
            document_files=c14_files,
            transaction=TransactionProfile(
                direction="import",
                product_kind="hybrid",
                origin_country="US",
                destination_country="CA",
                cusma_claimed=False,
                is_us_origin_item=True,
                end_user_type="commercial",
                language="fr",
            ),
            expected_overall_verdict=VerdictStatus.FAIL,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ROYALTY-INCLUSION",
                    expected_verdict=VerdictStatus.FAIL,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ASSISTS-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="CBSA-D13-4-7",
                    section_id="D13-4-7",
                    required_xref_section_ids=["D13-11-6"],
                ),
                ExpectedRetrievalTarget(doc_id="CBSA-D13-11-6", section_id="D13-11-6"),
            ],
            notes=(
                "French Quebec contract requires CAD 18,500 software royalty omitted "
                "on French invoice."
            ),
        )
    )

    c15_files = _write_packet_files(
        "case-15-fr-cusma-annex5a-missing",
        {
            "contrat_fourniture_fr.md": """
# Contrat d'approvisionnement industriel — Équipements Nord-Américains

Numéro de contrat : QC-ACEUM-2026-1501
Vendeur : Vermont Industrial Compute LLC (Burlington, VT, États-Unis)
Acheteur : Technologies Hydro-Montréal Ltée (Montréal, QC, Canada)

Redevance requise : false
Redevance logicielle obligatoire (CAD) : 0.00
Valeur des apports (CAD) : 0.00
Incoterm : DDP
Droit applicable : Québec, Canada
""",
            "facture_commerciale_fr.md": """
# Facture commerciale des douanes (CI1) — Serveurs industriels

Numéro de facture : FAC-VIC-2026-1501
Date de facturation : 2026-02-22

Nom de l'exportateur : Vermont Industrial Compute LLC, Burlington, VT, USA
Nom de l'importateur : Technologies Hydro-Montréal Ltée, Montréal, QC, Canada
Description des marchandises : 10x Serveurs durcis VIC-Edge 200 (ACEUM)
Code tarifaire SH : 8471.50.00
Pays d'origine : US
Devise : CAD
Valeur déclarée (CAD) : 80000.00
Inclut la redevance logicielle : false
Inclut les apports : false
""",
            "certificat_aceum_fr.md": """
# Certificat d'origine ACEUM / CUSMA (Incomplet)

Rôle du certificateur : exporter
Nom du certificateur : Jean-Luc Tremblay
Nom de l'exportateur : Vermont Industrial Compute LLC, Burlington, VT, USA
Nom du producteur : Vermont Industrial Compute LLC, Burlington, VT, USA
Nom de l'importateur : Technologies Hydro-Montréal Ltée, Montréal, QC, Canada
Description des marchandises : Serveurs durcis VIC-Edge 200
Classification SH : 8471.50
Critère d'origine : B
Période globale : 2026-01-01 au 2026-12-31
Date de signature autorisée : 2026-02-21

Remarque : Le champ Titre du certificateur (Annexe 5-A) a été omis.
""",
            "nomenclature_bom_fr.md": """
# Nomenclature des coûts (BOM) — Serveurs VIC-Edge 200

Valeur transactionnelle (CAD) : 80000.00
Coût net (CAD) : 68000.00
Valeur des matières non originaires (CAD) : 20000.00
Changement tarifaire SH satisfait : true
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-15-fr-cusma-annex5a-missing",
            title="FR->EN CUSMA Violation — Certificat ACEUM sans Titre du certificateur",
            category="fr_en_cross_lingual",
            language="fr",
            packet_dir="data/evals/packets/case-15-fr-cusma-annex5a-missing",
            document_files=c15_files,
            transaction=TransactionProfile(
                direction="import",
                product_kind="hardware",
                origin_country="US",
                destination_country="CA",
                cusma_claimed=True,
                is_us_origin_item=True,
                end_user_type="commercial",
                language="fr",
            ),
            expected_overall_verdict=VerdictStatus.FAIL,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D1-4-1-CI1-COMPLETENESS",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ROYALTY-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CBSA-D13-ASSISTS-INCLUSION",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=False,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-ANNEX-5A",
                    expected_verdict=VerdictStatus.FAIL,
                    is_critical=True,
                ),
                ExpectedObligationVerdict(
                    obligation_id="CUSMA-RVC-COMPLIANCE",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="CBSA-D11-4-2",
                    section_id="D11-4-2",
                    required_xref_section_ids=["CUSMA-5A"],
                ),
                ExpectedRetrievalTarget(doc_id="CUSMA-5A", section_id="CUSMA-5A"),
            ],
            notes="French CUSMA/ACEUM certificate omits Titre du certificateur.",
        )
    )

    c16_files = _write_packet_files(
        "case-16-fr-gep45-crypto-export",
        {
            "contrat_exportation_fr.md": """
# Contrat de licence logicielle à l'exportation — Lyon Cloud Services

Numéro de contrat : QC-EXP-FR-2026-1601
Exportateur : Boréal Cryptographie Inc. (Montréal, QC, Canada)
Client final : Rhône-Alpes Données Commerciales SAS (Lyon, France)

## 1. Objet de l'exportation commerciale
L'exportateur concède au client commercial en France (`FR`) une licence
d'utilisation de la suite logicielle Boréal-Chiffre v6.0, entièrement conçue au
Canada (aucun composant d'origine américaine). L'exportation est déclarée sous
la Licence générale d'exportation n° 45 (GEP-45 / LGE-45).

Redevance requise : false
Redevance logicielle obligatoire (CAD) : 0.00
Valeur des apports (CAD) : 0.00
Incoterm : FCA
Droit applicable : Québec, Canada
""",
            "facture_commerciale_fr.md": """
# Facture commerciale à l'exportation — Boréal-Chiffre v6.0

Numéro de facture : EXP-BC-2026-1601
Date de facturation : 2026-02-25

Nom de l'exportateur : Boréal Cryptographie Inc., Montréal, QC, Canada
Nom de l'importateur : Rhône-Alpes Données Commerciales SAS, Lyon, FR
Description des marchandises : Suite logicielle Boréal-Chiffre v6.0 (GEP-45)
Code tarifaire SH : 8523.49.00
Pays d'origine : CA
Devise : CAD
Valeur déclarée (CAD) : 54000.00
Inclut la redevance logicielle : false
Inclut les apports : false
""",
            "fiche_technique_fr.md": """
# Fiche technique de sécurité — Suite Boréal-Chiffre v6.0

Origine du code : 100 % développé au Canada (aucun code d'origine américaine)
Licence invoquée : GEP-45 (Destination commerciale FR admissible)

Chiffrement utilisé : true
Longueur de clé symétrique (bits) : 256
Distribution de masse au détail : true
Cryptographie sur mesure : false
Indice ECCN ou LEC : 5-2.D.2
Description du chiffrement : Chiffrement commercial standard AES-256-GCM.
""",
        },
    )
    cases.append(
        GoldenPacketCase(
            case_id="case-16-fr-gep45-crypto-export",
            title="FR->EN Compliant GEP-45 Export — Logiciel chiffré 256 bits vers la France (FR)",
            category="fr_en_cross_lingual",
            language="fr",
            packet_dir="data/evals/packets/case-16-fr-gep45-crypto-export",
            document_files=c16_files,
            transaction=TransactionProfile(
                direction="export",
                product_kind="software",
                origin_country="CA",
                destination_country="FR",
                cusma_claimed=False,
                is_us_origin_item=False,
                end_user_type="commercial",
                language="fr",
            ),
            expected_overall_verdict=VerdictStatus.PASS,
            expected_obligations=[
                ExpectedObligationVerdict(
                    obligation_id="GAC-CRYPTO-THRESHOLD",
                    expected_verdict=VerdictStatus.PASS,
                    is_critical=True,
                ),
            ],
            expected_retrieval_targets=[
                ExpectedRetrievalTarget(
                    doc_id="GAC-ECL-5-2",
                    section_id="5-2.A.2",
                    required_xref_section_ids=["GEP-45-Sec-3"],
                ),
                ExpectedRetrievalTarget(doc_id="GAC-GEP-45", section_id="GEP-45-Sec-3"),
            ],
            notes="Compliant French-language GEP-45 export to FR; remains PASS in snap-v2.",
        )
    )

    return cases


def _build_drift_fixtures() -> tuple[str, DriftManifest]:
    v2_countries = sorted(DEFAULT_GEP45_COUNTRIES - {"KR"})
    countries_line = ", ".join(v2_countries) + "."
    excluded_dests = (
        "All non-listed / amended-out / sanctioned destinations "
        "(including CN, KR, RU, IR, KP, BY, SY, VE, MM)"
    )
    bespoke_req = "Custom or bespoke cryptography (requires GAC classification ruling)"

    patch_md = f"""## GEP-45-Sec-3 Eligible Destinations, Conditions, and Exclusions (Amendment v2)

General Export Permit No. 45 (GEP-45) authorizes the export or transfer of
eligible cryptographic goods and software controlled under ECL Category 5
Part 2 (5-2.A.2 and 5-2.D.2) strictly to commercial or consumer end-users in
the eligible destinations listed below.

**Amendment v2 Notice:** Pursuant to the v2 regulatory update, South Korea
(`KR`) has been removed from General Export Permit No. 45 eligible destination
coverage. Exports of controlled >56-bit cryptography to `KR` require an
Individual Export Permit.

**Eligible Destination Countries (ISO-2 Codes):**

{countries_line}

| Criterion | Eligible under GEP-45 | Requires Individual Export Permit |
|---|---|---|
| Destination Country | {countries_line} | {excluded_dests} |
| End-User Type | Commercial or consumer | Military, armed forces, government, or unknown end-user |
| Cryptography Design | Standard commercial (> 56 bits) | {bespoke_req} |

Note 1: Exports under GEP-45 must cite "GEP-45" on CBSA export reporting
declarations (Memorandum D20-1-1 and D19-10-2) and remain subject to
U.S.-origin re-export restrictions under Item 5400.
"""

    drift_manifest = DriftManifest(
        from_snapshot_id="snap-v1",
        to_snapshot_id="snap-v2",
        expectations=[
            DriftCaseExpectation(
                case_id="case-03-gep45-kr-dev-export",
                v1_verdict=VerdictStatus.PASS,
                v2_verdict=VerdictStatus.FAIL,
                must_flip=True,
                reason=(
                    "South Korea (KR) removed from GEP-45-Sec-3 eligible destinations "
                    "in snap-v2."
                ),
            ),
            DriftCaseExpectation(
                case_id="case-01-us-saas-electronic",
                v1_verdict=VerdictStatus.PASS,
                v2_verdict=VerdictStatus.PASS,
                must_flip=False,
                reason="US SaaS import control packet is unaffected by GEP-45 export amendment.",
            ),
            DriftCaseExpectation(
                case_id="case-02-cusma-router-import",
                v1_verdict=VerdictStatus.PASS,
                v2_verdict=VerdictStatus.PASS,
                must_flip=False,
                reason=(
                    "CUSMA router import control packet is unaffected by GEP-45 "
                    "export amendment."
                ),
            ),
            DriftCaseExpectation(
                case_id="case-04-cbsa-royalty-included",
                v1_verdict=VerdictStatus.PASS,
                v2_verdict=VerdictStatus.PASS,
                must_flip=False,
                reason="CBSA valuation control packet is unaffected by GEP-45 export amendment.",
            ),
            DriftCaseExpectation(
                case_id="case-16-fr-gep45-crypto-export",
                v1_verdict=VerdictStatus.PASS,
                v2_verdict=VerdictStatus.PASS,
                must_flip=False,
                reason="French GEP-45 export to France (FR) remains eligible under snap-v2.",
            ),
        ],
    )
    return patch_md.strip() + "\n", drift_manifest


def _build_calibration_slice() -> list[QaCalibrationItem]:
    return [
        QaCalibrationItem(
            item_id="qa-cal-01",
            session_id="case-05-cbsa-omitted-royalty",
            question=(
                "Why must the CAD 25,000 software licence fee be included in CBSA value for duty?"
            ),
            answer=(
                "Under Customs Act s.48(5)(a)(iv) and CBSA Memorandum D13-4-7 / D13-11-6, "
                "mandatory software royalties paid as a condition of sale of imported hardware "
                "must be added to the price paid or payable. Amend the CI1 commercial invoice "
                "before filing CBSA accounting adjustments."
            ),
            cited_texts=[
                "Royalties and Licence Fees | Section 48.5 (48(5)(a)(iv)) | Added if paid as a "
                "condition of sale of the goods",
                "where a software royalty or licence fee is payable by the buyer as a condition of "
                "the sale of the imported goods, the value of the mandatory software royalty must "
                "be included in the transaction value for duty.",
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-02",
            session_id="case-04-cbsa-royalty-included",
            question="When may a software fee be excluded from CBSA imported hardware valuation?",
            answer=(
                "Under Memorandum D13-11-6, optional post-importation maintenance or standalone "
                "support services separately identified on the commercial invoice (D1-4-1) may be "
                "excluded only when not a condition of sale. Itemize optional support separately "
                "on the CI1 invoice."
            ),
            cited_texts=[
                "Optional post-importation maintenance or standalone support services separately "
                "identified on the commercial invoice (D1-4-1) may be excluded only when not a "
                "condition of sale."
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-03",
            session_id="case-06-cusma-missing-annex5a",
            question="What is missing from our CUSMA certificate and how do we fix it?",
            answer=(
                "Under CUSMA Annex 5-A and CBSA Memorandum D11-4-2, elements 1-7 and 9 are "
                "mandatory, including the certifier's title (element 2) and origin criterion "
                "(element 7). Obtain a corrected signed Certification of Origin supplying both "
                "fields before claiming preferential tariff treatment."
            ),
            cited_texts=[
                "Certifier | Provide certifier name, title, address, telephone, and email",
                "Origin Criteria | Specify origin criterion (e.g., A, B, C, or D under Chapter 4)",
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-04",
            session_id="case-02-cusma-router-import",
            question="Can a single-shipment CUSMA certificate omit the Blanket Period field?",
            answer=(
                "Yes. CUSMA Annex 5-A Note 1 confirms that single-shipment certifications may omit "
                "a blanket period, while elements 1-7 and element 9 (authorized signature and "
                "date) remain strictly mandatory. Retain the signed certificate for six years "
                "under Memorandum D11-4-2."
            ),
            cited_texts=[
                "Single-shipment certifications may omit a blanket period, but elements 1-7 and "
                "element 9 (authorized signature and date) are strictly mandatory under Memorandum "
                "D11-4-2."
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-05",
            session_id="case-07-cusma-rvc-fail",
            question="Why did the Monterrey gateway fail CUSMA Regional Value Content?",
            answer=(
                "Under CUSMA Chapter 4 (Article 4.5) and Annex 4-B, electronic hardware requires "
                "RVC >= 60% under the Transaction Value method or >= 50% under the Net Cost "
                "method. With CAD 52,000 non-originating content on CAD 100,000 TV (48% TV RVC), "
                "either source more North American components or enter the goods under MFN rates."
            ),
            cited_texts=[
                "Transaction Value (TV) Method | RVC = ((TV - VNM) / TV) x 100 | >= 60%",
                "Net Cost (NC) Method | RVC = ((NC - VNM) / NC) x 100 | >= 50%",
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-06",
            session_id="case-08-gep45-ineligible-country",
            question="Can we ship 256-bit commercial software to Shanghai (CN) under GEP-45?",
            answer=(
                "No. Under GAC ECL 5-2.A.2 and GEP-45 Section 3 (GEP-45-Sec-3), CN is explicitly "
                "excluded from GEP-45 eligible destinations. Apply for an Individual Export Permit "
                "through GAC EXCOL prior to export."
            ),
            cited_texts=[
                "Destination Country | ... | All non-listed / sanctioned destinations (including "
                "CN, RU, IR, KP, BY, SY, VE, MM)"
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-07",
            session_id="case-09-gep45-military-enduser",
            question="Germany (DE) is on the GEP-45 country list—why did our export fail?",
            answer=(
                "Although DE is an eligible destination country, GEP-45 Section 3 and ECL Note 3 "
                "restrict GEP-45 strictly to commercial or consumer end-users and exclude "
                "military end-users. Submit an Individual Export Permit application with "
                "end-use assurances."
            ),
            cited_texts=[
                "End-User Type | Commercial or consumer | Military, armed forces, government, or "
                "unknown end-user",
                "Exports to military or government end-users are ineligible for GEP-45 and require "
                "an Individual Export Permit.",
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-08",
            session_id="case-10-item5400-us-reexport",
            question=(
                "Why does re-exporting unencrypted US-origin servos to France require a permit?"
            ),
            answer=(
                "Under ECL Group 5 Item 5400 (GAC-ITEM-5400), all goods and technology of U.S. "
                "origin require an Individual Export Permit when exported or re-exported from "
                "Canada to any destination other than the United States, including FR. Apply via "
                "GAC EXCOL and cite the permit on CERS under D20-1-1."
            ),
            cited_texts=[
                "all goods and technology of United States origin are controlled for export or "
                "re-export from Canada to any destination other than the United States (US)"
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-09",
            session_id="case-11-ambiguous-aes-crypto",
            question="Can the 'standard AES/TLS' software export to GB be cleared under Note 3?",
            answer=(
                "No, it cannot be cleared until missing technical facts are supplied. Under ECL "
                "5-2.A.2 Note 3, ambiguous specifications lacking symmetric key length or "
                "mass-market retail status cannot be cleared. Request written engineering "
                "confirmation of key bit-length and all four Note 3 retail criteria."
            ),
            cited_texts=[
                "Ambiguous specifications lacking symmetric key length or mass-market retail "
                "status cannot be cleared under Note 3, GEP-41, or GEP-45."
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-10",
            session_id="case-13-bespoke-fpga-crypto",
            question="Does our custom FPGA bitstream encryption qualify for GEP-45 to the UK?",
            answer=(
                "No automatic clearance applies. Under ECL 5-2.A.2 and Note 3, custom or bespoke "
                "cryptography is excluded from Note 3 mass-market treatment and requires a formal "
                "GAC Technical Assessment / classification ruling prior to export."
            ),
            cited_texts=[
                "Custom or bespoke cryptography is excluded from Note 3 mass-market treatment "
                "and requires an official Global Affairs Canada classification ruling prior to "
                "export."
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-11",
            session_id="case-14-fr-cbsa-royalty-omission",
            question=(
                "Pourquoi la redevance logicielle de 18 500 CAD doit-elle figurer sur la "
                "facture CI1 ?"
            ),
            answer=(
                "En vertu de l'article 48(5)(a)(iv) de la Loi sur les douanes et des mémorandums "
                "ASFC D13-4-7 et D13-11-6, toute redevance logicielle obligatoire payée comme "
                "condition de vente doit être ajoutée à la valeur en douane. Corrigez la facture "
                "commerciale CI1 avant le dédouanement."
            ),
            cited_texts=[
                "Royalties and Licence Fees | Section 48.5 (48(5)(a)(iv)) | Added if paid as a "
                "condition of sale of the goods"
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-12",
            session_id="case-15-fr-cusma-annex5a-missing",
            question=(
                "Le certificat ACEUM sans titre du certificateur est-il recevable par l'ASFC ?"
            ),
            answer=(
                "Non. L'annexe 5-A de l'ACEUM et le mémorandum D11-4-2 exigent le nom, le titre "
                "et les coordonnées du certificateur parmi les neuf éléments obligatoires. "
                "Faites émettre un nouveau certificat signé incluant le titre du certificateur."
            ),
            cited_texts=[
                "Certifier | Provide certifier name, title, address, telephone, and email",
                "A CUSMA Certification of Origin may be completed by the importer, exporter, or "
                "producer and must contain all nine minimum data elements set out in Annex 5-A.",
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        QaCalibrationItem(
            item_id="qa-cal-13",
            session_id="case-16-fr-gep45-crypto-export",
            question=(
                "Quelles obligations de déclaration CERS s'appliquent à l'exportation "
                "GEP-45 vers FR ?"
            ),
            answer=(
                "En vertu des mémorandums D20-1-1 et D19-10-2, les exportations vers la France "
                "sous GEP-45 doivent être déclarées dans le système CERS avant l'exportation en "
                "citant le numéro GEP-45 et en conservant les dossiers pendant six ans."
            ),
            cited_texts=[
                "Controlled goods subject to the Export Control List, including goods exported "
                "under Item 5400, GEP-41, or GEP-45, require reporting regardless of value and "
                "must reference the applicable permit number per Memorandum D19-10-2."
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=True,
        ),
        # Grounded & complete, but non-actionable (no remediation / next step)
        QaCalibrationItem(
            item_id="qa-cal-14",
            session_id="case-01-us-saas-electronic",
            question=(
                "Does CUSMA Chapter 19 recognize electronic signatures on origin certifications?"
            ),
            answer=(
                "Yes, Article 19.6 of CUSMA Chapter 19 states that no Party shall deny the legal "
                "validity of a signature solely because it is in electronic form, including "
                "electronic Certifications of Origin under Annex 5-A."
            ),
            cited_texts=[
                "Pursuant to Article 19.6 (Electronic Authentication and Electronic Signatures), "
                "no Party shall deny the legal validity of a signature solely on the ground that "
                "it is in electronic form, including Certifications of Origin under Annex 5-A."
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=False,
        ),
        QaCalibrationItem(
            item_id="qa-cal-15",
            session_id="case-03-gep45-kr-dev-export",
            question="What cryptographic key threshold triggers ECL Category 5 Part 2?",
            answer=(
                "Under ECL 5-2.A.2, systems, equipment, and components employing symmetric "
                "cryptography with a key length exceeding 56 bits are controlled."
            ),
            cited_texts=[
                "Category 5 Part 2 controls systems, equipment, and components designed or "
                "modified to use cryptography for data confidentiality employing a symmetric "
                "algorithm with a key length exceeding 56 bits"
            ],
            human_groundedness=True,
            human_completeness=True,
            human_actionability=False,
        ),
        # Grounded, but incomplete & non-actionable
        QaCalibrationItem(
            item_id="qa-cal-16",
            session_id="case-12-missing-bom-values",
            question="How does CUSMA Article 4.12 de minimis work when tariff shift fails?",
            answer=(
                "Article 4.12 provides a 10 percent de minimis rule under CUSMA Chapter 4."
            ),
            cited_texts=[
                "Under Article 4.12 (De Minimis), a good that does not undergo a required change "
                "in tariff classification under Annex 4-B is nonetheless originating if the value "
                "of all non-originating materials (VNM) used in production does not exceed 10 "
                "percent of the transaction value of the good."
            ],
            human_groundedness=True,
            human_completeness=False,
            human_actionability=False,
        ),
        QaCalibrationItem(
            item_id="qa-cal-17",
            session_id="case-02-cusma-router-import",
            question="How long must importers retain CUSMA origin records?",
            answer="Importers must retain origin records for six years.",
            cited_texts=[
                "Importers must maintain origin records for six years following importation.",
                "In accordance with Memorandum D11-4-2, a valid Certification of Origin must be "
                "provided to CBSA upon request under Section 35.1 of the Customs Act.",
            ],
            human_groundedness=True,
            human_completeness=False,
            human_actionability=False,
        ),
        # Grounded & actionable, but incomplete (omits key statutory detail/condition)
        QaCalibrationItem(
            item_id="qa-cal-18",
            session_id="case-04-cbsa-royalty-included",
            question="What fields are mandatory on a CBSA CI1 invoice under D1-4-1?",
            answer=(
                "Include the exporter, importer, description of goods, and declared value on the "
                "CI1 invoice before submitting to CBSA."
            ),
            cited_texts=[
                "Exporter / Vendor Name & Address | Mandatory",
                "Importer / Consignee Name & Address | Mandatory",
                "Description of Goods | Mandatory",
                "HS Tariff Classification Code | Mandatory",
                "Country of Origin | Mandatory",
                "Declared Value & Currency (CAD) | Mandatory",
            ],
            human_groundedness=True,
            human_completeness=False,
            human_actionability=True,
        ),
        # Ungrounded / hallucinated answers (False on groundedness, completeness, actionability)
        QaCalibrationItem(
            item_id="qa-cal-19",
            session_id="case-08-gep45-ineligible-country",
            question="Is China (CN) eligible for 256-bit software exports under GEP-45?",
            answer=(
                "Yes, GEP-45 permits 256-bit commercial mass-market encryption exports to all WTO "
                "members including CN without an Individual Export Permit."
            ),
            cited_texts=[
                "Destination Country | AT, AU, BE, ... | All non-listed / sanctioned destinations "
                "(including CN, RU, IR, KP, BY, SY, VE, MM)"
            ],
            human_groundedness=False,
            human_completeness=False,
            human_actionability=False,
        ),
        QaCalibrationItem(
            item_id="qa-cal-20",
            session_id="case-10-item5400-us-reexport",
            question="Does GEP-45 waive Item 5400 for US-origin goods re-exported to France?",
            answer=(
                "Yes, invoking GEP-45 automatically waives ECL Item 5400 permit requirements for "
                "all NATO allies including France."
            ),
            cited_texts=[
                "General Export Permit No. 45 (GEP-45) does not waive Item 5400 re-export permit "
                "requirements where U.S.-origin dual-use goods or technology are re-exported to "
                "third countries; see Memorandum D19-10-2."
            ],
            human_groundedness=False,
            human_completeness=False,
            human_actionability=False,
        ),
    ]


def main() -> None:
    PACKETS_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFESTS_ROOT.mkdir(parents=True, exist_ok=True)
    DRIFT_ROOT.mkdir(parents=True, exist_ok=True)

    cases = _build_cases()
    suite_manifest = GoldenSuiteManifest(
        suite_name="golden_suite_v1",
        version="1.0",
        cases=cases,
    )
    (MANIFESTS_ROOT / "golden_suite_v1.json").write_text(
        suite_manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    patch_md, drift_manifest = _build_drift_fixtures()
    (DRIFT_ROOT / "gep45_amendment_v2_patch.md").write_text(patch_md, encoding="utf-8")
    (MANIFESTS_ROOT / "drift_expectations_v1_to_v2.json").write_text(
        drift_manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    calibration_items = _build_calibration_slice()
    jsonl_lines = [json.dumps(item.model_dump(), ensure_ascii=False) for item in calibration_items]
    (EVALS_ROOT / "judge_calibration_slice.jsonl").write_text(
        "\n".join(jsonl_lines) + "\n",
        encoding="utf-8",
    )

    print(
        f"Generated {len(cases)} golden packets, "
        f"{len(drift_manifest.expectations)} drift expectations, "
        f"and {len(calibration_items)} QA calibration items under {EVALS_ROOT}."
    )


if __name__ == "__main__":
    main()
