"""Bilingual (EN/FR) deterministic and optional LLM-fallback deal-packet extractor."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from typing import Any, Literal

import yaml

from compliance_copilot.audit.schemas import (
    ExtractedBomSummary,
    ExtractedCommercialInvoice,
    ExtractedContract,
    ExtractedCusmaCertificate,
    ExtractedDealPacket,
    ExtractedTechSpec,
    TransactionProfile,
)
from compliance_copilot.domain.models import DocumentRole
from compliance_copilot.ports.llm import LlmPort

_FRONTMATTER_RE = re.compile(r"^\s*---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_KV_LINE_RE = re.compile(r"^\s*(?:[-*•]\s*)?([^:\n]{2,80}?)\s*:\s*(.+?)\s*$")
_TABLE_ROW_RE = re.compile(r"^\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*$")
_INCOTERM_RE = re.compile(r"\b(EXW|FCA|CPT|CIP|DAP|DPU|DDP|FAS|FOB|CFR|CIF)\b")
_HARDWARE_OS_NOUN_RE = (
    r"(?!\s*(?:arm|mcu|cpu|microcontroller|processor|architecture|os|linux|windows|bus|"
    r"system|register|platform|chip|core|kernel|compiler|word)\b)"
)
_EXPLICIT_KEY_BITS_RE = re.compile(
    r"\b(?:"
    r"aes[- ]?(56|128|192|256)\b"
    r"|(?:key(?:\s+length|\s+size)?|symmetric(?:\s+key)?|cipher|crypto(?:graphic)?(?:\s+key)?"
    r"|cl[ée](?:\s+sym[ée]trique)?|(?:encrypt\w*|chiffre\w*)\s+(?:key|cl[ée]))"
    r"(?:\s*[:=]\s*|\s+(?:of|is|at|length|size|de|[àa])\s+|\s+)(\d{2,4})[- ]?(?:bit|bits)\b"
    + _HARDWARE_OS_NOUN_RE
    + r"|(?:encrypt\w*|chiffre\w*)\s*[:=]\s*(\d{2,4})[- ]?(?:bit|bits)\b"
    + _HARDWARE_OS_NOUN_RE
    + r"(?=\s*(?:$|[.,;\r\n]|(?:aes|key|symmetric|cipher|encrypt\w*"
    + r"|crypto\w*|cl[ée]|chiffre\w*)\b))"
    r"|(\d{2,4})[- ]?(?:bit|bits)\b"
    + _HARDWARE_OS_NOUN_RE
    + r"(?:\s+(?:symmetric|secret|session|master|encryption|cryptographic|de|[àa]))?\s+"
    r"(?:key|symmetric|cipher|encrypt\w*|crypto\w*|aes|chacha20|3des|des|tls|ssl|"
    r"cl[ée]|chiffre\w*)\b"
    r")",
    re.IGNORECASE,
)
_ENCRYPTION_TERM_RE = re.compile(
    r"\b(?:aes|chacha20|3des|des|rsa|ecc|tls|ssl|encrypt\w*|chiffre\w*|cryptograph\w*)\b",
    re.IGNORECASE,
)
_NO_ENCRYPTION_RE = re.compile(
    r"\b(?:no\s+encryption|without\s+encryption|unencrypted|aucun\s+chiffrement|"
    r"sans\s+chiffrement|non\s+chiffr[ée])\b",
    re.IGNORECASE,
)
_NO_CRYPTO_PROSE_RE = re.compile(
    r"\b(?:no|without|aucun(?:e)?|sans)\s+(?:module\s+(?:de\s+)?)?"
    r"(?:encryption|cryptograph\w*|crypto\w*|chiffre\w*)"
    r"|\b(?:unencrypted|non\s+chiffr[ée])\b",
    re.IGNORECASE,
)
_BESPOKE_CRYPTO_RE = re.compile(
    r"\b(?:custom\s+cryptograph\w*|bespoke\s+cryptograph\w*|custom/bespoke|"
    r"cryptographie\s+sur\s+mesure|chiffrement\s+personnalis[ée])\b",
    re.IGNORECASE,
)
_NO_ROYALTY_RE = re.compile(
    r"\b(?:no\s+(?:mandatory\s+)?(?:software\s+)?royalt|aucune\s+redevance|sans\s+redevance)\b",
    re.IGNORECASE,
)
_ROYALTY_PROSE_RE = re.compile(
    r"\b(?:mandatory\s+software\s+royalt\w*|condition\s+of\s+sale|redevance\s+logicielle|"
    r"condition\s+de\s+vente)\b",
    re.IGNORECASE,
)

_PLACEHOLDER_STRINGS = frozenset(
    {
        "",
        "missing",
        "none",
        "null",
        "n/a",
        "na",
        "tbd",
        "unspecified",
        "unknown",
        "pending",
        "[omitted]",
        "[missing]",
        "omitted",
        "non spécifié",
        "non specifie",
        "inconnu",
        "manquant",
        "à déterminer",
        "a determiner",
    }
)

_TRUE_TOKENS = frozenset(
    {
        "true",
        "yes",
        "oui",
        "1",
        "y",
        "o",
        "included",
        "inclus",
        "incluse",
        "satisfied",
        "satisfait",
        "satisfaite",
        "required",
        "obligatoire",
    }
)

_FALSE_TOKENS = frozenset(
    {
        "false",
        "no",
        "non",
        "0",
        "n",
        "excluded",
        "exclu",
        "exclue",
        "omitted",
        "omis",
        "omise",
        "not included",
        "non inclus",
        "non incluse",
        "not satisfied",
        "non satisfait",
        "not required",
        "non obligatoire",
    }
)


def _norm_key(raw: str) -> str:
    cleaned = unicodedata.normalize("NFKC", raw).casefold()
    cleaned = re.sub(r"[*`]+", "", cleaned)
    cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
    cleaned = re.sub(r"[\s_]+", " ", cleaned).strip(" :-")
    return cleaned


def _clean_val(raw: Any) -> str | None:
    if raw is None:
        return None
    text = unicodedata.normalize("NFKC", str(raw)).strip()
    text = re.sub(r"^\*{1,2}|\*{1,2}$", "", text).strip()
    if text.casefold() in _PLACEHOLDER_STRINGS:
        return None
    return text


def _parse_bool(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    val = _clean_val(raw)
    if val is None:
        return None
    low = val.casefold()
    if low in _TRUE_TOKENS:
        return True
    if low in _FALSE_TOKENS:
        return False
    if low.startswith(("yes,", "yes ", "oui,", "oui ", "true ", "included")):
        return True
    if low.startswith(("no,", "no ", "non,", "non ", "false ", "excluded", "not ")):
        return False
    return None


def _parse_amount(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    val = _clean_val(raw)
    if val is None:
        return None
    # Strip trailing prose after numbers when structured line has extra words
    match = re.search(r"[-+]?\d[\d\s,\u00a0\u202f]*(?:[.,]\d+)?", val)
    if not match:
        return None
    num_str = match.group(0)
    num_str = re.sub(r"[\s\u00a0\u202f]+", "", num_str)
    if "," in num_str and "." in num_str:
        num_str = num_str.replace(",", "")
    elif "," in num_str:
        if re.search(r",\d{1,2}$", num_str):
            num_str = num_str.replace(",", ".")
        else:
            num_str = num_str.replace(",", "")
    try:
        return float(num_str)
    except ValueError:
        return None


def _parse_int(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    val = _clean_val(raw)
    if val is None:
        return None
    match = re.search(r"\b(\d+)\b", val)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _collect_structured_kv(text: str) -> dict[str, Any]:
    """Collect normalized key-value pairs from JSON, YAML front-matter, tables, and Key: Value."""
    kv: dict[str, Any] = {}

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    kv[_norm_key(str(k))] = v
        except json.JSONDecodeError:
            pass

    for json_match in _JSON_FENCE_RE.finditer(text):
        try:
            loaded = json.loads(json_match.group(1))
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    kv[_norm_key(str(k))] = v
        except json.JSONDecodeError:
            pass

    fm_match = _FRONTMATTER_RE.match(text)
    if fm_match:
        try:
            loaded_yaml = yaml.safe_load(fm_match.group(1))
            if isinstance(loaded_yaml, dict):
                for k, v in loaded_yaml.items():
                    kv[_norm_key(str(k))] = v
        except yaml.YAMLError:
            pass

    for line in text.splitlines():
        t_match = _TABLE_ROW_RE.match(line)
        if t_match:
            raw_k, raw_v = t_match.group(1), t_match.group(2)
            if set(raw_k.strip()) <= {"-", ":"} or set(raw_v.strip()) <= {"-", ":"}:
                continue
            nk = _norm_key(raw_k)
            if nk and nk not in {"field", "champ", "element", "clé", "key"}:
                kv[nk] = raw_v.strip()
            continue

        kv_match = _KV_LINE_RE.match(line)
        if kv_match:
            raw_k, raw_v = kv_match.group(1), kv_match.group(2)
            nk = _norm_key(raw_k)
            if nk:
                kv[nk] = raw_v.strip()

    return kv


_UNSAFE_SUBSTRING_PREFIXES = (
    "non-",
    "non ",
    "no ",
    "not ",
    "pre-",
    "pre ",
    "post-",
    "post ",
    "without ",
    "sans ",
    "aucun ",
    "aucune ",
)
_UNSAFE_SUBSTRING_WORDS_RE = re.compile(
    r"\b(?:exemption|exempt|note|comment|check|exclusion|except)\b"
)


def _lookup_entry(
    kv: dict[str, Any],
    aliases: Sequence[str],
    *,
    allow_substring: bool = True,
) -> tuple[bool, Any]:
    for alias in aliases:
        norm_alias = _norm_key(alias)
        if norm_alias in kv:
            return True, kv[norm_alias]
    if not allow_substring:
        return False, None
    for alias in aliases:
        norm_alias = _norm_key(alias)
        if len(norm_alias.split()) < 2:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(norm_alias)}(?!\w)")
        for k, v in kv.items():
            if k.startswith(_UNSAFE_SUBSTRING_PREFIXES) or _UNSAFE_SUBSTRING_WORDS_RE.search(k):
                continue
            if pattern.search(k):
                return True, v
    return False, None


def _lookup(
    kv: dict[str, Any],
    aliases: Sequence[str],
    *,
    allow_substring: bool = True,
) -> Any:
    _, val = _lookup_entry(kv, aliases, allow_substring=allow_substring)
    return val


def _extract_prose_key_bits(text: str) -> int | None:
    bits: list[int] = []
    for match in _EXPLICIT_KEY_BITS_RE.finditer(text):
        for group_idx in range(1, 5):
            val_str = match.group(group_idx)
            if val_str is not None:
                bits.append(int(val_str))
                break
    return max(bits) if bits else None


_CRYPTO_META_KEYS = frozenset(
    {
        "uses encryption",
        "encryption used",
        "utilise le chiffrement",
        "chiffrement utilisé",
        "chiffrement utilise",
        "chiffrement",
        "encryption",
        "is custom bespoke crypto",
        "custom/bespoke crypto",
        "custom bespoke crypto",
        "custom crypto",
        "bespoke crypto",
        "cryptographie sur mesure",
        "chiffrement personnalisé",
        "chiffrement personnalise",
        "encryption description",
        "description du chiffrement",
        "eccn or ecl hint",
        "eccn",
        "ecl",
        "ecl hint",
        "classification",
        "indice eccn ou lec",
    }
)


def _positive_crypto_evidence_text(text: str) -> str:
    """Return text with negative crypto phrases and non-positive KV key labels stripped."""
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, dict):
                parts = [
                    _NO_CRYPTO_PROSE_RE.sub(" ", str(v))
                    for v in loaded.values()
                    if v is not None and _parse_bool(v) is not False
                ]
                return "\n".join(parts)
        except json.JSONDecodeError:
            pass

    evidence_lines: list[str] = []
    for line in text.splitlines():
        t_match = _TABLE_ROW_RE.match(line)
        if t_match:
            raw_k, raw_v = t_match.group(1), t_match.group(2)
            clean_v = _NO_CRYPTO_PROSE_RE.sub(" ", raw_v)
            nk = _norm_key(raw_k)
            if nk in _CRYPTO_META_KEYS or _parse_bool(raw_v) is False:
                evidence_lines.append(clean_v)
            else:
                evidence_lines.append(f"{raw_k} {clean_v}")
            continue

        kv_match = _KV_LINE_RE.match(line)
        if kv_match:
            raw_k, raw_v = kv_match.group(1), kv_match.group(2)
            clean_v = _NO_CRYPTO_PROSE_RE.sub(" ", raw_v)
            nk = _norm_key(raw_k)
            if nk in _CRYPTO_META_KEYS or _parse_bool(raw_v) is False:
                evidence_lines.append(clean_v)
            else:
                evidence_lines.append(f"{raw_k} {clean_v}")
            continue

        evidence_lines.append(_NO_CRYPTO_PROSE_RE.sub(" ", line))

    return "\n".join(evidence_lines)


def _extract_contract(text: str) -> ExtractedContract:
    kv = _collect_structured_kv(text)

    royalty_raw = _lookup(
        kv,
        [
            "mandatory_software_royalty_cad",
            "mandatory software royalty",
            "software royalty",
            "royalty amount",
            "redevance logicielle obligatoire",
            "redevance logicielle",
            "montant de la redevance",
        ],
    )
    royalty_amt = _parse_amount(royalty_raw) or 0.0

    royalty_req_raw = _lookup(
        kv,
        [
            "royalty_required",
            "royalty required",
            "redevance obligatoire",
            "redevance requise",
        ],
    )
    royalty_req_bool = _parse_bool(royalty_req_raw)
    if royalty_req_bool is None:
        if royalty_amt > 0.0:
            royalty_req = True
        elif _NO_ROYALTY_RE.search(text):
            royalty_req = False
        else:
            royalty_req = bool(_ROYALTY_PROSE_RE.search(text))
    else:
        royalty_req = royalty_req_bool or royalty_amt > 0.0

    assist_raw = _lookup(
        kv,
        [
            "assist_value_cad",
            "buyer assists value",
            "buyer assists",
            "assist value",
            "assists value",
            "assists",
            "valeur des apports",
            "apports de l'acheteur",
            "apports",
            "outillage",
        ],
    )
    assist_amt = _parse_amount(assist_raw) or 0.0

    incoterm_raw = _clean_val(_lookup(kv, ["incoterm", "incoterms"]))
    if incoterm_raw is not None:
        inc_match = _INCOTERM_RE.search(incoterm_raw.upper())
        incoterm = inc_match.group(1) if inc_match else incoterm_raw
    else:
        inc_match = _INCOTERM_RE.search(text)
        incoterm = inc_match.group(1) if inc_match else None

    gov_law = _clean_val(
        _lookup(
            kv,
            ["governing_law", "governing law", "droit applicable", "loi applicable"],
        )
    )

    quotes: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.search(
            r"(royalt|redevance|assist|apport|outillage|condition of sale|condition de vente)",
            stripped,
            re.IGNORECASE,
        ):
            quotes.append(stripped)
        if len(quotes) >= 5:
            break

    return ExtractedContract(
        royalty_required=royalty_req,
        mandatory_software_royalty_cad=royalty_amt,
        assist_value_cad=assist_amt,
        incoterm=incoterm,
        governing_law=gov_law,
        evidence_quotes=quotes,
    )


def _extract_invoice(text: str) -> ExtractedCommercialInvoice:
    kv = _collect_structured_kv(text)

    declared_raw = _lookup(
        kv,
        [
            "declared_value_cad",
            "declared value",
            "total declared value",
            "value for duty",
            "price paid or payable",
            "invoice total",
            "total value",
            "valeur déclarée",
            "valeur declaree",
            "montant total",
            "prix payé ou à payer",
            "total facture",
        ],
    )
    declared_val = _parse_amount(declared_raw)

    currency = _clean_val(_lookup(kv, ["currency", "devise"])) or "CAD"
    currency = currency.upper()[:8]

    inc_royalty = _parse_bool(
        _lookup(
            kv,
            [
                "includes_software_royalty",
                "includes software royalty",
                "software royalty included",
                "royalty included",
                "inclut redevance logicielle",
                "inclut la redevance logicielle",
                "redevance logicielle incluse",
                "redevance incluse",
            ],
        )
    )
    inc_assists = _parse_bool(
        _lookup(
            kv,
            [
                "includes_assists",
                "includes assists",
                "assists included",
                "inclut apports",
                "inclut les apports",
                "apports inclus",
            ],
        )
    )

    exporter = _clean_val(
        _lookup(
            kv,
            [
                "exporter_name",
                "exporter name",
                "exporter",
                "vendor",
                "seller",
                "exportateur",
                "nom de l'exportateur",
                "vendeur",
                "fournisseur",
            ],
        )
    )
    importer = _clean_val(
        _lookup(
            kv,
            [
                "importer_name",
                "importer name",
                "importer",
                "consignee",
                "buyer",
                "importateur",
                "nom de l'importateur",
                "destinataire",
                "acheteur",
            ],
        )
    )
    hs_code = _clean_val(
        _lookup(
            kv,
            [
                "hs_tariff_code",
                "hs tariff code",
                "hs tariff classification",
                "hs classification",
                "hs code",
                "tariff code",
                "code sh",
                "code tarifaire sh",
                "classement sh",
                "classification sh",
                "numéro tarifaire",
                "numero tarifaire",
            ],
        )
    )
    origin = _clean_val(
        _lookup(
            kv,
            [
                "country_of_origin",
                "country of origin",
                "origin country",
                "pays d'origine",
                "pays dorigine",
                "origine",
            ],
        )
    )
    desc = _clean_val(
        _lookup(
            kv,
            [
                "description_of_goods",
                "description of goods",
                "goods description",
                "description des marchandises",
                "désignation des marchandises",
                "designation des marchandises",
                "description",
            ],
        )
    )

    return ExtractedCommercialInvoice(
        declared_value_cad=declared_val,
        currency=currency,
        includes_software_royalty=bool(inc_royalty) if inc_royalty is not None else False,
        includes_assists=bool(inc_assists) if inc_assists is not None else False,
        exporter_name=exporter,
        importer_name=importer,
        hs_tariff_code=hs_code,
        country_of_origin=origin,
        description_of_goods=desc,
    )


def _normalize_certifier_role(raw: Any) -> Literal["importer", "exporter", "producer"] | None:
    val = _clean_val(raw)
    if val is None:
        return None
    low = val.casefold()
    if "export" in low:
        return "exporter"
    if "import" in low:
        return "importer"
    if "produc" in low or "product" in low:
        return "producer"
    return None


def _extract_cusma(text: str) -> ExtractedCusmaCertificate:
    kv = _collect_structured_kv(text)

    role = _normalize_certifier_role(
        _lookup(
            kv,
            [
                "certifier_role",
                "certifier role",
                "certifier type",
                "qualité du certificateur",
                "qualite du certificateur",
                "rôle du certificateur",
                "role du certificateur",
            ],
        )
    )
    cert_name = _clean_val(
        _lookup(kv, ["certifier_name", "certifier name", "nom du certificateur"])
    )
    cert_title = _clean_val(
        _lookup(
            kv,
            [
                "certifier_title",
                "certifier title",
                "titre du certificateur",
                "poste du certificateur",
                "title",
                "titre",
            ],
        )
    )
    exporter = _clean_val(
        _lookup(
            kv,
            ["exporter_name", "exporter name", "exporter", "exportateur", "nom de l'exportateur"],
        )
    )
    producer = _clean_val(
        _lookup(
            kv,
            ["producer_name", "producer name", "producer", "producteur", "nom du producteur"],
        )
    )
    importer = _clean_val(
        _lookup(
            kv,
            ["importer_name", "importer name", "importer", "importateur", "nom de l'importateur"],
        )
    )
    hs_cls = _clean_val(
        _lookup(
            kv,
            [
                "hs_classification",
                "hs classification",
                "hs tariff",
                "hs code",
                "classement sh",
                "classification sh",
                "code sh",
            ],
        )
    )
    criterion = _clean_val(
        _lookup(
            kv,
            [
                "origin_criterion",
                "origin criterion",
                "origin criteria",
                "critère d'origine",
                "critere d'origine",
                "critère dorigine",
            ],
        )
    )
    blanket = _clean_val(
        _lookup(
            kv,
            [
                "blanket_period",
                "blanket period",
                "période globale",
                "periode globale",
                "période couverte",
            ],
        )
    )
    sig_date = _clean_val(
        _lookup(
            kv,
            [
                "authorized_signature_date",
                "authorized signature date",
                "signature date",
                "signed date",
                "date de signature autorisée",
                "date de signature autorisee",
                "date de signature",
            ],
        )
    )

    return ExtractedCusmaCertificate(
        certifier_role=role,
        certifier_name=cert_name,
        certifier_title=cert_title,
        exporter_name=exporter,
        producer_name=producer,
        importer_name=importer,
        hs_classification=hs_cls,
        origin_criterion=criterion,
        blanket_period=blanket,
        authorized_signature_date=sig_date,
    )


def _extract_tech_spec(text: str) -> ExtractedTechSpec:
    kv = _collect_structured_kv(text)

    uses_enc_raw = _lookup(
        kv,
        [
            "uses_encryption",
            "uses encryption",
            "encryption used",
            "utilise le chiffrement",
            "chiffrement utilisé",
            "chiffrement utilise",
            "chiffrement",
            "encryption",
        ],
        allow_substring=False,
    )
    uses_enc_bool = _parse_bool(uses_enc_raw)
    positive_text = _positive_crypto_evidence_text(text)
    has_positive_enc = bool(
        _ENCRYPTION_TERM_RE.search(positive_text)
        or _extract_prose_key_bits(positive_text) is not None
    )
    if has_positive_enc:
        uses_enc = True
    elif uses_enc_bool is not None:
        uses_enc = uses_enc_bool
    elif _NO_ENCRYPTION_RE.search(text):
        uses_enc = False
    else:
        uses_enc = False

    key_bits_found, key_bits_raw = _lookup_entry(
        kv,
        [
            "symmetric_key_bits",
            "symmetric key length",
            "symmetric key bits",
            "key length",
            "key size",
            "longueur de clé symétrique",
            "longueur de cle symetrique",
            "longueur de clé",
            "longueur de cle",
            "taille de clé",
            "taille de cle",
        ],
        allow_substring=False,
    )
    key_bits = _parse_int(key_bits_raw)
    if key_bits is None and not key_bits_found:
        # Only inspect prose for explicit numeric crypto bit-length when no structured
        # key_length / symmetric_key_bits field was provided; plain "AES encryption" stays None.
        key_bits = _extract_prose_key_bits(text)
    elif uses_enc and key_bits is not None:
        prose_bits = _extract_prose_key_bits(text)
        if prose_bits is not None and prose_bits > key_bits:
            key_bits = prose_bits

    mass_market_raw = _lookup(
        kv,
        [
            "is_mass_market_retail",
            "mass-market retail",
            "mass market retail",
            "mass market",
            "mass-market",
            "note 3 mass-market",
            "grand public",
            "vente au détail grand public",
            "vente au detail grand public",
            "distribution de masse au détail",
            "distribution de masse au detail",
            "distribution de masse",
        ],
    )
    mass_market = _parse_bool(mass_market_raw)

    bespoke_raw = _lookup(
        kv,
        [
            "is_custom_bespoke_crypto",
            "custom/bespoke crypto",
            "custom bespoke crypto",
            "custom crypto",
            "bespoke crypto",
            "cryptographie sur mesure",
            "chiffrement personnalisé",
            "chiffrement personnalise",
        ],
    )
    bespoke_bool = _parse_bool(bespoke_raw)
    is_bespoke = bool(_BESPOKE_CRYPTO_RE.search(text)) if bespoke_bool is None else bespoke_bool

    eccn_hint = _clean_val(
        _lookup(
            kv,
            ["eccn_or_ecl_hint", "eccn", "ecl", "ecl hint", "classification", "indice eccn ou lec"],
        )
    )
    enc_desc = _clean_val(
        _lookup(
            kv,
            [
                "encryption_description",
                "encryption description",
                "description du chiffrement",
                "algorithm",
                "algorithme",
            ],
        )
    )
    if enc_desc is None and uses_enc:
        enc_desc = text.strip()[:240]

    return ExtractedTechSpec(
        uses_encryption=uses_enc,
        symmetric_key_bits=key_bits,
        is_mass_market_retail=mass_market,
        is_custom_bespoke_crypto=is_bespoke,
        eccn_or_ecl_hint=eccn_hint,
        encryption_description=enc_desc,
    )


def _extract_bom(text: str) -> ExtractedBomSummary:
    kv = _collect_structured_kv(text)

    tv = _parse_amount(
        _lookup(
            kv,
            [
                "transaction_value_cad",
                "transaction value",
                "valeur transactionnelle",
            ],
        )
    )
    nc = _parse_amount(
        _lookup(
            kv,
            [
                "net_cost_cad",
                "net cost",
                "coût net",
                "cout net",
            ],
        )
    )
    non_orig = _parse_amount(
        _lookup(
            kv,
            [
                "non_originating_value_cad",
                "non-originating value",
                "non originating value",
                "non-originating material value",
                "valeur des matières non originaires",
                "valeur des matieres non originaires",
                "matières non originaires",
                "matieres non originaires",
            ],
        )
    )
    tariff_shift = _parse_bool(
        _lookup(
            kv,
            [
                "hs_tariff_change_satisfied",
                "hs tariff change satisfied",
                "tariff shift satisfied",
                "tariff change satisfied",
                "changement tarifaire sh satisfait",
                "changement de classification tarifaire",
            ],
        )
    )

    return ExtractedBomSummary(
        transaction_value_cad=tv,
        net_cost_cad=nc,
        non_originating_value_cad=non_orig,
        hs_tariff_change_satisfied=tariff_shift,
    )


class PacketExtractor:
    """Extracts structured deal-packet facts from EN/FR documents (+ optional LLM fallback)."""

    def __init__(self, llm_port: LlmPort | None = None) -> None:
        self._llm_port = llm_port

    def extract(
        self,
        session_id: str,
        documents: Sequence[tuple[DocumentRole, str]],
        tx: TransactionProfile,
    ) -> ExtractedDealPacket:
        """Deterministically parse bilingual deal-packet documents into ExtractedDealPacket."""
        grouped: dict[DocumentRole, list[str]] = {}
        raw_sections_by_doc: dict[str, str] = {}

        for role, text in documents:
            grouped.setdefault(role, []).append(text)

        for role, chunks in grouped.items():
            raw_sections_by_doc[role.value] = "\n\n---\n\n".join(chunks)

        contract = (
            _extract_contract(raw_sections_by_doc[DocumentRole.CONTRACT.value])
            if DocumentRole.CONTRACT in grouped
            else None
        )
        invoice = (
            _extract_invoice(raw_sections_by_doc[DocumentRole.COMMERCIAL_INVOICE.value])
            if DocumentRole.COMMERCIAL_INVOICE in grouped
            else None
        )
        cusma_cert = (
            _extract_cusma(raw_sections_by_doc[DocumentRole.CUSMA_CERTIFICATE.value])
            if DocumentRole.CUSMA_CERTIFICATE in grouped
            else None
        )
        tech_spec = (
            _extract_tech_spec(raw_sections_by_doc[DocumentRole.TECH_SPEC.value])
            if DocumentRole.TECH_SPEC in grouped
            else None
        )
        bom = (
            _extract_bom(raw_sections_by_doc[DocumentRole.BOM_SUMMARY.value])
            if DocumentRole.BOM_SUMMARY in grouped
            else None
        )

        return ExtractedDealPacket(
            session_id=session_id,
            transaction=tx,
            contract=contract,
            invoice=invoice,
            cusma_certificate=cusma_cert,
            tech_spec=tech_spec,
            bom=bom,
            raw_sections_by_doc=raw_sections_by_doc,
        )

    async def aextract(
        self,
        session_id: str,
        documents: Sequence[tuple[DocumentRole, str]],
        tx: TransactionProfile,
        llm_port: LlmPort | None = None,
    ) -> ExtractedDealPacket:
        """Extract deterministically, then run optional LlmPort fallback on unstructured gaps."""
        packet = self.extract(session_id=session_id, documents=documents, tx=tx)
        port = llm_port or self._llm_port
        if port is None:
            return packet

        if (
            packet.tech_spec is not None
            and DocumentRole.TECH_SPEC.value in packet.raw_sections_by_doc
            and packet.tech_spec.uses_encryption
            and (
                packet.tech_spec.symmetric_key_bits is None
                or packet.tech_spec.is_mass_market_retail is None
            )
        ):
            raw_tech = packet.raw_sections_by_doc[DocumentRole.TECH_SPEC.value]
            llm_res = await port.generate_structured(
                system_prompt=(
                    "Extract exact cryptographic facts from the technical specification. "
                    "Do NOT guess missing symmetric_key_bits or is_mass_market_retail; leave "
                    "them null if not explicitly stated."
                ),
                user_prompt=raw_tech,
                schema=ExtractedTechSpec,
                temperature=0.0,
            )
            merged_tech = packet.tech_spec.model_copy(
                update={
                    k: v
                    for k, v in llm_res.parsed.model_dump().items()
                    if v is not None and getattr(packet.tech_spec, k) is None
                }
            )
            packet = packet.model_copy(update={"tech_spec": merged_tech})

        if (
            packet.invoice is not None
            and DocumentRole.COMMERCIAL_INVOICE.value in packet.raw_sections_by_doc
            and packet.invoice.declared_value_cad is None
        ):
            raw_inv = packet.raw_sections_by_doc[DocumentRole.COMMERCIAL_INVOICE.value]
            llm_inv = await port.generate_structured(
                system_prompt="Extract commercial invoice fields accurately from the text.",
                user_prompt=raw_inv,
                schema=ExtractedCommercialInvoice,
                temperature=0.0,
            )
            merged_inv = packet.invoice.model_copy(
                update={
                    k: v
                    for k, v in llm_inv.parsed.model_dump().items()
                    if v is not None and getattr(packet.invoice, k) is None
                }
            )
            packet = packet.model_copy(update={"invoice": merged_inv})

        return packet
