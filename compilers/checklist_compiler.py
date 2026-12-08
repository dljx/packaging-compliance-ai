"""
compilers/checklist_compiler.py
────────────────────────────────
Phase 1 — Decoupled Async Compiler: Regulatory Checklist Rules

Supports two source types:
  PDF  → CHK-01.pdf (FMCG Client Master Regulatory Checklist, multi-country, 9 pages)
         CHK-01 (Rev.04) filled-in product checklists
  CSV  → PKG_KidsPack_Packaging_Check_List.xlsx - Checklist.csv
         (Ice Cream Division item-numbered checklist, 29 items, TH+MY scope)

Observed document structures from real files:
  CHK-01 PDF:
    - Document No: CHK-01, Revision No. 04, Issued: 15 Sep 2020
    - Page 1: Header + Common Requirements section
    - Pages 2–N: Per-country sections (MALAYSIA REQUIREMENTS, SINGAPORE REQUIREMENTS, etc.)
    - Section headers are all-caps with "REQUIREMENTS" suffix
    - Each requirement row is a free-text sentence with reviewer columns (R&D/SRA/CM/BM)

  Kids Pack CSV:
    - Header rows 0–3: title, language scope, product name, blank
    - Row 4: column headers (blank, blank, R&D, SRA(TH), SRA, RM, BM)
    - Rows 5–50: item_number | description | reviewer marks ...
    - Footer rows: reviewer initials + legend
    - Countries are declared in header row 1 ("for Distribution in TH and MY")

Pipeline per file:
  1. Detect file type (PDF vs CSV) from GCS object name or local path.
  2. Extract raw text:
       PDF  → Document AI LAYOUT_PARSER → page text + table cells
       CSV  → Python csv.reader (UTF-8-BOM safe)
  3. For PDF: detect country section boundaries by scanning for all-caps
     "XX REQUIREMENTS" headers. Split text per country.
  4. Pass per-country text to Gemini 2.5 Pro with structured output to
     extract ChecklistRule objects.
  5. Soft-delete old rules matching (country, checklist_version).
  6. Insert new ChecklistRule rows into Checklist_Rules.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from google.cloud import bigquery, documentai_v1 as documentai, storage
from langchain_google_vertexai import ChatVertexAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from schemas.bq_schemas import (
    DATASET_ID,
    TABLE_SRA_CHECKLIST_RULES,
    get_table_ref,
)
from schemas.pydantic_models import ChecklistRule, Country

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEMINI_MODEL = "gemini-2.5-pro"
GCP_LOCATION = "us-central1"

# Document AI — LAYOUT_PARSER processor handles both form and tabular PDFs.
# Create via: gcloud beta documentai processors create --type=LAYOUT_PARSER
DOCUMENT_AI_LOCATION = "us"          # or "eu"
DOCUMENT_AI_PROCESSOR_ID = "YOUR_LAYOUT_PARSER_PROCESSOR_ID"   # set at deploy time

# Country section header pattern for CHK-01 multi-country PDFs
# Pattern matches "MALAYSIA REQUIREMENTS", "SINGAPORE REQUIREMENTS R&D SRA CM BM", etc.
# Trailing reviewer column headers after REQUIREMENTS are ignored via \b instead of $.
_COUNTRY_SECTION_PATTERN = re.compile(
    r"^([A-Z][A-Z\s]+?)\s+REQUIREMENTS\b", re.MULTILINE
)

# Mapping from CHK-01 country section header text → ISO code
_SECTION_HEADER_TO_ISO: dict[str, str] = {
    "MALAYSIA": "MY",
    "SINGAPORE": "SG",
    "THAILAND": "TH",
    "CAMBODIA": "KH",
    "VIETNAM": "VN",
    "CHINA": "CN",
    "HONG KONG": "HK",
    "COMMON": "COMMON",    # Not a country — applied to all
}


class CompilerException(Exception):
    """Raised when a compiler step fails unrecoverably."""


# ---------------------------------------------------------------------------
# Internal structured output model for Gemini
# ---------------------------------------------------------------------------

class _ChecklistRuleItem(BaseModel):
    rule_text: str
    font_size_mm: Optional[float] = None     # e.g. 1.5 from "min 1.5mm"
    font_size_pt: Optional[float] = None     # e.g. 4.0 from "min 4 point"
    formatting_requirement: Optional[str] = None   # e.g. "BOLD", "CAPS", "ITALIC"
    mandatory_warning_string: Optional[str] = None # e.g. "UNSUITABLE FOR PHENYLKETONURICS"
    product_type: Optional[str] = "ALL"
    # Values: ALL, ISOTONIC, ENERGY_DRINK, DAIRY, ICE_CREAM, JUICE, RTD_TEA, WATER,
    #         CARBONATED_SOFT_DRINK, FLAVOURED_DRINK, SNACKS, CANNED_FOOD
    category: Optional[str] = None
    # Values from RuleCategory enum:
    #   TYPOGRAPHY, WARNINGS, LOGOS, INGREDIENTS_NIP, LEGAL_LINES,
    #   STORAGE_USAGE, REGIONAL_TRANSLATIONS, CLAIMS_MARKETING


class _ChecklistExtractionResult(BaseModel):
    rules: list[_ChecklistRuleItem]
    checklist_version: Optional[str] = None  # e.g. "Rev.04"
    document_title: Optional[str] = None


# ---------------------------------------------------------------------------
# Document AI: PDF text extraction
# ---------------------------------------------------------------------------

def _extract_text_via_document_ai(
    pdf_bytes: bytes,
    project_id: str,
) -> str:
    """
    Send PDF bytes to Document AI LAYOUT_PARSER and return concatenated text.
    Falls back to pdfplumber if Document AI is not yet configured.
    """
    if DOCUMENT_AI_PROCESSOR_ID == "YOUR_LAYOUT_PARSER_PROCESSOR_ID":
        logger.warning(
            "Document AI processor ID not configured — falling back to pdfplumber."
        )
        return _extract_text_pdfplumber(pdf_bytes)

    client = documentai.DocumentProcessorServiceClient(
        client_options={"api_endpoint": f"{DOCUMENT_AI_LOCATION}-documentai.googleapis.com"}
    )
    processor_name = client.processor_path(
        project_id, DOCUMENT_AI_LOCATION, DOCUMENT_AI_PROCESSOR_ID
    )

    raw_document = documentai.RawDocument(
        content=pdf_bytes, mime_type="application/pdf"
    )
    request = documentai.ProcessRequest(
        name=processor_name, raw_document=raw_document
    )

    try:
        response = client.process_document(request=request)
    except Exception as exc:
        raise CompilerException(
            f"Document AI processing failed: {exc}"
        ) from exc

    # Concatenate all page text from the document layout
    full_text = response.document.text
    logger.info(
        "Document AI extracted %d characters from PDF.", len(full_text)
    )
    return full_text


def _extract_text_pdfplumber(pdf_bytes: bytes) -> str:
    """
    Fallback PDF text extractor using pdfplumber (no GCP dependency).
    Used when Document AI processor is not yet provisioned.
    """
    try:
        import pdfplumber
    except ImportError as exc:
        raise CompilerException(
            "pdfplumber not installed and Document AI not configured. "
            "Run: pip install pdfplumber"
        ) from exc

    text_parts: list[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
    return "\n".join(text_parts)


# ---------------------------------------------------------------------------
# GCS helper
# ---------------------------------------------------------------------------

def _read_bytes_from_gcs_or_local(path: str) -> bytes:
    """
    Read file bytes from either a GCS URI (gs://...) or a local file path.
    """
    if path.startswith("gs://"):
        parts = path[5:].split("/", 1)
        bucket_name, blob_name = parts[0], parts[1]
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        return blob.download_as_bytes()
    else:
        return Path(path).read_bytes()


# ---------------------------------------------------------------------------
# Country section parser for CHK-01 multi-country PDF
# ---------------------------------------------------------------------------

def _split_text_by_country_section(full_text: str) -> dict[str, str]:
    """
    Split CHK-01 full text into per-country sections by detecting
    all-caps "XX REQUIREMENTS" headers.

    Returns:
        dict mapping ISO country code (or "COMMON") → section text.
        "COMMON" section rules apply to all countries.
    """
    sections: dict[str, str] = {}
    matches = list(_COUNTRY_SECTION_PATTERN.finditer(full_text))

    if not matches:
        # No country sections found — treat entire document as COMMON
        logger.warning(
            "No country section headers found in PDF. Treating as COMMON."
        )
        return {"COMMON": full_text}

    for i, match in enumerate(matches):
        header_text = match.group(1).strip()
        iso_code = _SECTION_HEADER_TO_ISO.get(header_text, header_text[:2])
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        sections[iso_code] = full_text[start:end].strip()
        logger.debug("Found section '%s' → ISO '%s', %d chars", header_text, iso_code, end - start)

    # Capture everything before the first section header as COMMON
    first_match_start = matches[0].start()
    if first_match_start > 100:  # meaningful pre-section content
        sections["COMMON"] = full_text[:first_match_start].strip()

    return sections


# ---------------------------------------------------------------------------
# CSV parser for item-numbered packaging checklist format
# ---------------------------------------------------------------------------

def _parse_checklist_csv(csv_bytes: bytes) -> tuple[list[str], list[tuple[str, str]]]:
    """
    Parse an item-numbered packaging checklist CSV.

    Expected format:
      - Header rows (0–4): optional title, language scope, product name, blank, column names
      - Data rows: item_number | description | reviewer columns ...
      - Country codes detected from any header row containing country names/codes

    Returns:
        (country_codes, items) where:
          country_codes → list of ISO codes derived from header row
          items → list of (item_number, description) tuples
    """
    text = csv_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)

    # ── Detect countries from header rows ─────────────────────────────────
    country_codes: list[str] = []
    for row in rows[:5]:
        raw = " ".join(row).upper()
        if "TH" in raw or "THAILAND" in raw:
            country_codes.append("TH")
        if "MY" in raw or "MALAYSIA" in raw:
            country_codes.append("MY")
        if "SG" in raw or "SINGAPORE" in raw:
            country_codes.append("SG")
    country_codes = list(dict.fromkeys(country_codes))  # deduplicate, preserve order
    if not country_codes:
        country_codes = ["MY"]  # conservative fallback
        logger.warning("Could not detect countries from CSV header — defaulting to MY.")

    # ── Extract item rows ─────────────────────────────────────────────────
    items: list[tuple[str, str]] = []
    # Skip header rows: find first row where col[0] looks like an item number
    _item_num_pattern = re.compile(r"^\d+[a-z]?$", re.IGNORECASE)
    for row in rows:
        if not row or len(row) < 2:
            continue
        item_num = row[0].strip()
        description = row[1].strip()
        if _item_num_pattern.match(item_num) and description:
            # Clean up embedded newlines and whitespace
            description = " ".join(description.split())
            items.append((item_num, description))

    logger.info(
        "Parsed CSV: %d items across countries %s", len(items), country_codes
    )
    return country_codes, items


# ---------------------------------------------------------------------------
# LLM rule extraction
# ---------------------------------------------------------------------------

def _build_llm() -> ChatVertexAI:
    return ChatVertexAI(
        model=GEMINI_MODEL,
        location=GCP_LOCATION,
        temperature=0.0,
        max_output_tokens=8192,
    )


def _extract_checklist_rules_via_llm(
    llm: ChatVertexAI,
    text_content: str,
    country_code: str,
    source_description: str,
) -> _ChecklistExtractionResult:
    """
    Use Gemini 2.5 Pro structured output to extract ChecklistRule objects
    from a body of text (one country section at a time).
    """
    structured_llm = llm.with_structured_output(_ChecklistExtractionResult)

    system_msg = SystemMessage(content=(
        "You are an expert in food and beverage labelling regulations across Southeast Asia and China. "
        "Extract every individual compliance rule from the provided checklist content. "
        "For each rule, capture:\n"
        "  • rule_text: the full rule as a clear, actionable sentence in English\n"
        "  • font_size_mm: minimum font size in mm if stated (e.g., 1.5 for 'min 1.5mm')\n"
        "  • font_size_pt: minimum font size in points if stated (e.g., 4.0 for 'min 4 point')\n"
        "  • formatting_requirement: BOLD, CAPS, ITALIC, UPPERCASE, etc. if mandated\n"
        "  • mandatory_warning_string: any verbatim text that must appear on pack verbatim\n"
        "  • product_type: which F&B product type this rule applies to. Use 'ALL' unless "
        "the rule explicitly restricts to a specific product type. Valid values: "
        "ALL, ISOTONIC, ENERGY_DRINK, DAIRY, ICE_CREAM, JUICE, RTD_TEA, WATER, "
        "CARBONATED_SOFT_DRINK, FLAVOURED_DRINK, SNACKS, CANNED_FOOD\n"
        "  • category: the functional label element this rule governs. "
        "Choose the SINGLE most appropriate value from this exact list:\n"
        "    TYPOGRAPHY        — font size, weight, formatting mandates (bold, caps, min size)\n"
        "    WARNINGS          — mandatory warning statements, advisory notices, prohibited phrases\n"
        "    LOGOS             — required regulatory logos, certification marks (Halal, Nutri-Grade, HCS)\n"
        "    INGREDIENTS_NIP   — NIP table format, nutrient declaration, ingredient list, allergens\n"
        "    LEGAL_LINES       — country of origin, manufacturer/importer details, lot code, BBD format\n"
        "    STORAGE_USAGE     — storage conditions, handling, serving, safe usage instructions\n"
        "    REGIONAL_TRANSLATIONS — bilingual or local-language requirements for any label element\n"
        "    CLAIMS_MARKETING  — health claims, nutrition claims, product descriptors, marketing copy\n"
        "Also extract the document version string (e.g., 'Rev.04') and document title "
        "if present. Output ALL rules — do not summarise or group them."
    ))

    human_msg = HumanMessage(content=(
        f"Document: {source_description}\n"
        f"Country Section: {country_code}\n\n"
        f"Content:\n{text_content[:12000]}"
    ))

    try:
        result: _ChecklistExtractionResult = structured_llm.invoke(
            [system_msg, human_msg]
        )
        return result
    except Exception as exc:
        raise CompilerException(
            f"Gemini checklist extraction failed for {source_description} "
            f"(country={country_code}): {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# BigQuery helpers
# ---------------------------------------------------------------------------

def _soft_delete_old_checklist_rules(
    bq_client: bigquery.Client,
    project_id: str,
    country: str,
    checklist_version: Optional[str],
    source_document_gcs: str,
) -> int:
    """
    Soft-delete previous active rules for the same country + document source.
    If checklist_version is provided, also matches on version for surgical updates.
    """
    where_clause = (
        "country = @country AND source_document_gcs = @source_gcs AND is_active = TRUE"
    )
    params = [
        bigquery.ScalarQueryParameter("country", "STRING", country),
        bigquery.ScalarQueryParameter("source_gcs", "STRING", source_document_gcs),
    ]
    if checklist_version:
        where_clause += " AND checklist_version = @version"
        params.append(
            bigquery.ScalarQueryParameter("version", "STRING", checklist_version)
        )

    query = f"""
        UPDATE `{project_id}.{DATASET_ID}.{TABLE_SRA_CHECKLIST_RULES}`
        SET is_active = FALSE
        WHERE {where_clause}
    """
    job = bq_client.query(
        query, job_config=bigquery.QueryJobConfig(query_parameters=params)
    )
    job.result()
    affected = job.num_dml_affected_rows or 0
    logger.info(
        "Soft-deleted %d checklist rule(s) for country=%s version=%s",
        affected, country, checklist_version,
    )
    return affected


def _insert_checklist_rules(
    bq_client: bigquery.Client,
    project_id: str,
    rules: list[ChecklistRule],
) -> None:
    if not rules:
        logger.warning("No checklist rules to insert.")
        return

    table_ref = get_table_ref(project_id, TABLE_SRA_CHECKLIST_RULES)
    rows = [
        {
            "rule_id": r.rule_id,
            "country": r.country.value,
            "rule_logic": r.rule_logic,
            "is_active": r.is_active,
            "checklist_version": r.checklist_version,
            "source_document_gcs": r.source_document_gcs,
            "product_type": r.product_type or "ALL",
            "category": r.category.value if r.category else None,
            "inserted_at": r.inserted_at.isoformat(),
        }
        for r in rules
    ]
    errors = bq_client.insert_rows_json(table_ref, rows)
    if errors:
        raise CompilerException(
            f"BQ insert into {TABLE_SRA_CHECKLIST_RULES} failed: {errors}"
        )
    logger.info("Inserted %d checklist rule(s).", len(rules))


# ---------------------------------------------------------------------------
# Rule builder
# ---------------------------------------------------------------------------

def _build_checklist_rules(
    items: list[_ChecklistRuleItem],
    country_code: str,
    checklist_version: Optional[str],
    source_document_gcs: str,
) -> list[ChecklistRule]:
    """
    Convert LLM-extracted items into ChecklistRule Pydantic objects
    with deterministic IDs.
    """
    now = datetime.now(timezone.utc)
    rules: list[ChecklistRule] = []

    # Resolve country — COMMON rules are duplicated for all supported countries
    if country_code == "COMMON":
        target_countries = [c.value for c in Country]
    else:
        target_countries = [country_code]

    for item in items:
        # Build enriched rule text with font size / formatting captured inline
        rule_text = item.rule_text
        if item.font_size_mm:
            rule_text = f"[Min font: {item.font_size_mm}mm] {rule_text}"
        if item.font_size_pt and not item.font_size_mm:
            rule_text = f"[Min font: {item.font_size_pt}pt] {rule_text}"
        if item.mandatory_warning_string:
            rule_text += (
                f" | Mandatory verbatim text: '{item.mandatory_warning_string}'"
            )

        for country in target_countries:
            rule_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{country}::{source_document_gcs}::{rule_text}",
                )
            )
            try:
                country_enum = Country(country)
            except ValueError:
                # Non-standard country code (e.g. HK) — store as MY fallback
                country_enum = Country.MY
                logger.warning(
                    "Unknown country code '%s' — storing rule under MY.", country
                )

            rules.append(
                ChecklistRule(
                    rule_id=rule_id,
                    country=country_enum,
                    rule_logic=rule_text,
                    is_active=True,
                    checklist_version=checklist_version,
                    source_document_gcs=source_document_gcs,
                    product_type=item.product_type or "ALL",
                    category=item.category,
                    inserted_at=now,
                )
            )
    return rules


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compile_checklist(
    source_path: str,
    project_id: str,
    country_override: Optional[str] = None,
) -> list[ChecklistRule]:
    """
    Full compiler pipeline for a checklist document (PDF or CSV).

    Args:
        source_path: GCS URI (gs://...) or local file path.
        project_id: GCP project ID.
        country_override: Force a specific country code (useful for
            product-specific checklists that lack country headers).

    Returns:
        List of ChecklistRule objects inserted into BQ.

    Raises:
        CompilerException: On any unrecoverable error.
    """
    bq_client = bigquery.Client(project=project_id)
    llm = _build_llm()
    path_lower = source_path.lower()
    all_inserted_rules: list[ChecklistRule] = []

    # ── Read raw bytes ─────────────────────────────────────────────────────
    try:
        raw_bytes = _read_bytes_from_gcs_or_local(source_path)
    except Exception as exc:
        raise CompilerException(
            f"Failed to read source file '{source_path}': {exc}"
        ) from exc

    # ── Branch: PDF vs CSV ─────────────────────────────────────────────────
    if path_lower.endswith(".pdf"):
        # ── PDF path ────────────────────────────────────────────────────────
        full_text = _extract_text_via_document_ai(raw_bytes, project_id)

        # Detect version string (e.g. "Rev.04", "Revision No. 04")
        version_match = re.search(
            r"Revision\s+No[\.\s]+(\w+)", full_text, re.IGNORECASE
        )
        checklist_version = f"Rev.{version_match.group(1)}" if version_match else None
        logger.info("Detected checklist version: %s", checklist_version)

        if country_override:
            # Product-specific checklist with country_override (single-country document)
            sections = {country_override: full_text}
        else:
            # Master CHK-01: split by country section headers
            sections = _split_text_by_country_section(full_text)

        logger.info(
            "Processing %d country section(s): %s",
            len(sections), list(sections.keys())
        )

        for country_code, section_text in sections.items():
            if len(section_text.strip()) < 50:
                logger.debug("Skipping near-empty section '%s'.", country_code)
                continue

            extraction = _extract_checklist_rules_via_llm(
                llm, section_text, country_code, source_path
            )
            # Use LLM-detected version if we didn't find one from regex
            effective_version = checklist_version or extraction.checklist_version

            if not extraction.rules:
                logger.warning(
                    "No rules extracted for country '%s' in '%s'.", country_code, source_path
                )
                continue

            rules = _build_checklist_rules(
                extraction.rules, country_code, effective_version, source_path
            )

            _soft_delete_old_checklist_rules(
                bq_client, project_id, country_code,
                effective_version, source_path
            )
            _insert_checklist_rules(bq_client, project_id, rules)
            all_inserted_rules.extend(rules)

            logger.info(
                "Compiled %d rule(s) for country='%s' from '%s'.",
                len(rules), country_code, source_path,
            )

    elif path_lower.endswith(".csv"):
        # ── CSV path (item-numbered checklist format) ───────────────────────
        detected_countries, items = _parse_checklist_csv(raw_bytes)

        if country_override:
            detected_countries = [country_override]

        # Combine all item descriptions into one text block for LLM
        combined_text = "\n".join(
            f"{num}. {desc}" for num, desc in items
        )

        for country_code in detected_countries:
            extraction = _extract_checklist_rules_via_llm(
                llm, combined_text, country_code, source_path
            )
            rules = _build_checklist_rules(
                extraction.rules, country_code,
                extraction.checklist_version, source_path
            )
            _soft_delete_old_checklist_rules(
                bq_client, project_id, country_code,
                extraction.checklist_version, source_path
            )
            _insert_checklist_rules(bq_client, project_id, rules)
            all_inserted_rules.extend(rules)

            logger.info(
                "Compiled %d rule(s) for country='%s' from CSV '%s'.",
                len(rules), country_code, source_path,
            )

    else:
        raise CompilerException(
            f"Unsupported file type for checklist compiler: '{source_path}'. "
            "Expected .pdf or .csv"
        )

    return all_inserted_rules


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    # Smoke test against the real local files
    TEST_FILES = [
        (r"data/samples/CHK-01.pdf", None),
        (r"/path/to/samples/KidsPack_Packaging Check List.xlsx - Checklist.csv", None),
        (
            r"data/samples/Energy Drink/"
            r"CHK-01 (Rev.04) Finished Artwork - Regulatory Checklist_(Energy Drink CAN 240ml).pdf",
            "MY",   # product-specific checklist, override country to MY
        ),
    ]
    for path, country in TEST_FILES:
        print(f"\n--- Compiling: {path} ---")
        rules = compile_checklist(path, project_id="your-gcp-project", country_override=country)
        print(f"Inserted {len(rules)} rule(s).")
