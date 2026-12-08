"""
compilers/specs_compiler.py
────────────────────────────
Phase 1 — Decoupled Async Compiler: Product Specification Rules

Targets (observed real document structures):
  SRA_EnergyCan.pdf  — Standard SPEC-02 form (Revision No. 02, 01 May 2019)
                    Bilingual EN/BM. 240ml can. Full NIP table. Explicit claims.
  SRA_KidsPack.pdf  — MEMO format (20 Nov 2023), NOT standard SPEC-02.
                    Bilingual EN/Thai. 212ml multipack. NIP in Thai column format.
  SRA_JUICE.pdf      — Standard SPEC-02 form. Bilingual EN/Chinese. 946ml Tetra Rex.
                    HK market. Signed-off April 2022.

Key extraction targets per document:
  • Product Name / SKU
  • Product Descriptor (food type descriptor for labelling)
  • Country of Use
  • Net Volume / Weight
  • Ingredient list (EN)
  • Nutritional Information Panel (NIP) → JSON object
  • Mandatory Claims (e.g. "High in Vitamin B3, B6", "Source of Vitamin C")
  • Halal certification reference
  • Allergen declarations
  • Mandatory statements (Country of Origin, Manufacturer info, storage conditions)

Pipeline:
  1. Read PDF bytes from GCS or local path.
  2. Extract text via Document AI (LAYOUT_PARSER).
  3. Detect document format: SPEC-02 form vs MEMO (via header pattern match).
  4. Pass full text to Gemini 2.5 Pro with format-aware prompt.
  5. Structured output → list[_SpecExtractionResult] (one per language/market).
  6. Derive canonical SKU from extraction or filename.
  7. Soft-delete existing active specs for this SKU.
  8. Insert new ProductSpec row into Product_Specs.
"""

from __future__ import annotations

import io
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from google.cloud import bigquery, documentai_v1 as documentai, storage
from langchain_google_vertexai import ChatVertexAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, field_validator

from schemas.bq_schemas import (
    DATASET_ID,
    TABLE_PRODUCT_SPECS,
    get_table_ref,
)
from schemas.pydantic_models import Country, ProductSpec

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEMINI_MODEL = "gemini-2.5-pro"
GCP_LOCATION = "us-central1"
DOCUMENT_AI_LOCATION = "us"
DOCUMENT_AI_PROCESSOR_ID = "YOUR_LAYOUT_PARSER_PROCESSOR_ID"

# Regex patterns for detecting SPEC-02 form vs MEMO
_FSRA02_HEADER_PATTERN = re.compile(
    r"PRODUCT\s+DETAILS\s+FOR.*?SPEC-02", re.IGNORECASE | re.DOTALL
)
_MEMO_HEADER_PATTERN = re.compile(r"^MEMO\b", re.MULTILINE | re.IGNORECASE)


class CompilerException(Exception):
    """Raised when a compiler step fails unrecoverably."""


# ---------------------------------------------------------------------------
# Internal structured output model for Gemini extraction
# ---------------------------------------------------------------------------

class _NIPRow(BaseModel):
    """One row of the Nutritional Information Panel."""
    nutrient: str                      # e.g. "Energy", "Protein", "Total Fat"
    per_100ml: Optional[str] = None    # e.g. "69 kcal" / "290 kJ"
    per_serving: Optional[str] = None  # e.g. "166 kcal" / "697 kJ"
    unit: Optional[str] = None         # e.g. "kcal", "g", "mg"


class _SpecExtractionResult(BaseModel):
    product_name: str
    product_sku: Optional[str] = None        # If explicitly listed
    product_descriptor: Optional[str] = None  # e.g. "Flavoured Drink"
    country_of_use: Optional[str] = None      # e.g. "Malaysia"
    net_volume: Optional[str] = None          # e.g. "240ml"
    ingredients_en: Optional[str] = None      # Full EN ingredient list
    nip_rows: list[_NIPRow] = []              # NIP table rows
    mandatory_claims: list[str] = []          # e.g. ["High in Vitamin B3, B6"]
    halal_reference: Optional[str] = None
    allergen_declaration: Optional[str] = None
    manufacturer_info: Optional[str] = None
    country_of_origin: Optional[str] = None
    storage_instructions: Optional[str] = None
    document_format: Optional[str] = None     # "SPEC-02" or "MEMO"
    document_revision: Optional[str] = None   # e.g. "Rev.02"
    document_date: Optional[str] = None

    @field_validator("mandatory_claims", mode="before")
    @classmethod
    def deduplicate_claims(cls, v):
        if isinstance(v, list):
            return list(dict.fromkeys(v))
        return v


# ---------------------------------------------------------------------------
# Document format detection
# ---------------------------------------------------------------------------

def _detect_document_format(text: str) -> str:
    """
    Classify the SRA document format from extracted text.
    Returns "SPEC-02", "MEMO", or "UNKNOWN".
    """
    if _FSRA02_HEADER_PATTERN.search(text):
        return "SPEC-02"
    if _MEMO_HEADER_PATTERN.search(text):
        return "MEMO"
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# SKU derivation
# ---------------------------------------------------------------------------

def _derive_sku(
    extraction: _SpecExtractionResult,
    source_path: str,
) -> str:
    """
    Derive a canonical product SKU from the extraction result or filename.

    Priority:
      1. Explicit product_sku from LLM extraction
      2. Derived from product_name + country_of_use + net_volume
      3. Fallback: filename stem

    Format: PRODUCT-COUNTRY-VOLUME (uppercase, hyphens, no spaces)
    """
    if extraction.product_sku:
        return extraction.product_sku.upper().replace(" ", "-")

    parts: list[str] = []

    if extraction.product_name:
        # Sanitise product name: keep alphanumeric + spaces, convert to hyphenated
        clean_name = re.sub(r"[^A-Za-z0-9\s]", "", extraction.product_name)
        parts.append("-".join(clean_name.upper().split()))

    if extraction.country_of_use:
        iso = _country_name_to_iso(extraction.country_of_use)
        parts.append(iso)

    if extraction.net_volume:
        clean_vol = re.sub(r"\s+", "", extraction.net_volume.upper())
        parts.append(clean_vol)

    if parts:
        return "-".join(parts)

    # Final fallback: filename stem
    return Path(source_path).stem.upper().replace(" ", "-")


def _country_name_to_iso(country_name: str) -> str:
    """Convert a country name string to ISO 3166-1 alpha-2 code."""
    mapping = {
        "malaysia": "MY",
        "singapore": "SG",
        "thailand": "TH",
        "cambodia": "KH",
        "vietnam": "VN",
        "viet nam": "VN",
        "china": "CN",
        "hong kong": "HK",
    }
    return mapping.get(country_name.lower().strip(), country_name[:2].upper())


# ---------------------------------------------------------------------------
# NIP → JSON serialisation
# ---------------------------------------------------------------------------

def _nip_rows_to_json(nip_rows: list[_NIPRow]) -> str:
    """
    Convert extracted NIP rows into a canonical JSON object.

    Output structure:
    {
      "Energy": {"per_100ml": "69 kcal (290 kJ)", "per_serving": "166 kcal (697 kJ)"},
      "Protein": {"per_100ml": "0.4 g", "per_serving": "1.0 g"},
      ...
    }
    """
    nip_dict: dict[str, dict] = {}
    for row in nip_rows:
        entry: dict = {}
        if row.per_100ml:
            entry["per_100ml"] = row.per_100ml
        if row.per_serving:
            entry["per_serving"] = row.per_serving
        if row.unit:
            entry["unit"] = row.unit
        nip_dict[row.nutrient] = entry
    return json.dumps(nip_dict, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Document AI / pdfplumber extraction (shared with checklist_compiler)
# ---------------------------------------------------------------------------

def _extract_text_via_document_ai(pdf_bytes: bytes, project_id: str) -> str:
    if DOCUMENT_AI_PROCESSOR_ID == "YOUR_LAYOUT_PARSER_PROCESSOR_ID":
        logger.warning(
            "Document AI processor not configured — falling back to pdfplumber."
        )
        return _extract_text_pdfplumber(pdf_bytes)

    client = documentai.DocumentProcessorServiceClient(
        client_options={
            "api_endpoint": f"{DOCUMENT_AI_LOCATION}-documentai.googleapis.com"
        }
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
        raise CompilerException(f"Document AI failed: {exc}") from exc

    return response.document.text


def _extract_text_pdfplumber(pdf_bytes: bytes) -> str:
    try:
        import pdfplumber
    except ImportError as exc:
        raise CompilerException(
            "pdfplumber not installed and Document AI not configured."
        ) from exc

    parts: list[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
    return "\n".join(parts)


def _read_bytes_from_gcs_or_local(path: str) -> bytes:
    if path.startswith("gs://"):
        bucket_name, blob_name = path[5:].split("/", 1)
        client = storage.Client()
        return client.bucket(bucket_name).blob(blob_name).download_as_bytes()
    return Path(path).read_bytes()


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------

def _build_llm() -> ChatVertexAI:
    return ChatVertexAI(
        model=GEMINI_MODEL,
        location=GCP_LOCATION,
        temperature=0.0,
        max_output_tokens=8192,
    )


def _extract_spec_via_llm(
    llm: ChatVertexAI,
    full_text: str,
    doc_format: str,
    source_path: str,
) -> _SpecExtractionResult:
    """
    Use Gemini 2.5 Pro structured output to extract product spec fields.

    Format-aware: the prompt adapts to SPEC-02 forms vs MEMO documents
    based on the detected document format.
    """
    structured_llm = llm.with_structured_output(_SpecExtractionResult)

    # ── System prompt adapts to document format ────────────────────────────
    if doc_format == "MEMO":
        format_guidance = (
            "This is an internal product specification MEMO (not a standard form). "
            "It contains ingredient listing, product descriptor, net volume, and a "
            "nutrition table which may be in bilingual format (primary language + local language column). "
            "Extract NIP values from whichever column contains numeric data. "
            "Derive the product SKU from the product name + country of use if not explicit."
        )
    elif doc_format == "SPEC-02":
        format_guidance = (
            "This is a standard SPEC-02 'Product Details for Artwork Labeling' form. "
            "It contains clearly labelled sections for Product Name, Formulation Code, "
            "Product Descriptor, Pack Size, Country of Use, Product Claims, Detail "
            "Ingredients, and a Nutrition Information Panel (NIP) table. "
            "The 'Formulation Code' can be used as the product_sku if no explicit SKU exists."
        )
    else:
        format_guidance = (
            "This is a product specification document. Extract all available product "
            "details, NIP values, and mandatory claims."
        )

    system_msg = SystemMessage(content=(
        "You are a Product Regulatory Affairs specialist at an F&B company. "
        "Extract structured product specification data from a labelling document.\n\n"
        f"{format_guidance}\n\n"
        "IMPORTANT rules:\n"
        "  • Extract ALL NIP rows — include Energy (both kcal and kJ if present), "
        "    Protein, Total Fat, Carbohydrates, Total Sugars, Sodium, and any "
        "    vitamins/minerals declared\n"
        "  • mandatory_claims must be verbatim strings that appear on-pack "
        "    (e.g., 'No Added Preservatives', 'Source of Calcium', 'Dairy Free', "
        "    'Nutri-Grade B', 'HALAL CERTIFIED', 'Keep Refrigerated')\n"
        "  • ingredients_en must be the English-language ingredient list only\n"
        "  • net_volume must include unit (e.g., '240ml', '946ml', '212ml (4x53ml)')\n"
        "  • If the document is bilingual, extract English values; use the numeric "
        "    values from whichever column is most readable"
    ))

    human_msg = HumanMessage(content=(
        f"Source file: {source_path}\n"
        f"Document format detected: {doc_format}\n\n"
        f"Full document text:\n\n{full_text[:14000]}"
    ))

    try:
        result: _SpecExtractionResult = structured_llm.invoke(
            [system_msg, human_msg]
        )
        result.document_format = doc_format
        return result
    except Exception as exc:
        raise CompilerException(
            f"Gemini spec extraction failed for '{source_path}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# BigQuery helpers
# ---------------------------------------------------------------------------

def _soft_delete_old_specs(
    bq_client: bigquery.Client,
    project_id: str,
    product_sku: str,
) -> int:
    """
    Soft-delete all active specs for the given product_sku.
    One active spec per SKU is enforced by this compiler.
    """
    query = f"""
        UPDATE `{project_id}.{DATASET_ID}.{TABLE_PRODUCT_SPECS}`
        SET is_active = FALSE
        WHERE product_sku = @sku AND is_active = TRUE
    """
    job = bq_client.query(
        query,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("sku", "STRING", product_sku)
            ]
        ),
    )
    job.result()
    affected = job.num_dml_affected_rows or 0
    logger.info(
        "Soft-deleted %d active spec(s) for SKU='%s'.", affected, product_sku
    )
    return affected


def _insert_product_spec(
    bq_client: bigquery.Client,
    project_id: str,
    spec: ProductSpec,
) -> None:
    table_ref = get_table_ref(project_id, TABLE_PRODUCT_SPECS)
    row = {
        "spec_id": spec.spec_id,
        "product_sku": spec.product_sku,
        "nip_json": spec.nip_json,
        "mandatory_claims": spec.mandatory_claims,
        "is_active": spec.is_active,
        "source_document_gcs": spec.source_document_gcs,
        "inserted_at": spec.inserted_at.isoformat(),
    }
    errors = bq_client.insert_rows_json(table_ref, [row])
    if errors:
        raise CompilerException(
            f"BQ insert into {TABLE_PRODUCT_SPECS} failed: {errors}"
        )
    logger.info(
        "Inserted spec for SKU='%s' (spec_id=%s).", spec.product_sku, spec.spec_id
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compile_product_spec(
    source_path: str,
    project_id: str,
    sku_override: Optional[str] = None,
) -> ProductSpec:
    """
    Full compiler pipeline for a single product specification document.

    Handles both SPEC-02 standard forms and MEMO-format product documents.

    Args:
        source_path: GCS URI (gs://...) or local file path to the SRA PDF.
        project_id: GCP project ID.
        sku_override: If provided, use this SKU instead of deriving from content.
                      Use when the product document lacks an explicit SKU/formulation code.

    Returns:
        ProductSpec object that was inserted into BQ.

    Raises:
        CompilerException: On any unrecoverable error.
    """
    bq_client = bigquery.Client(project=project_id)
    llm = _build_llm()

    # ── Step 1: Read PDF bytes ─────────────────────────────────────────────
    try:
        pdf_bytes = _read_bytes_from_gcs_or_local(source_path)
    except Exception as exc:
        raise CompilerException(
            f"Failed to read source file '{source_path}': {exc}"
        ) from exc

    # ── Step 2: Extract text ───────────────────────────────────────────────
    full_text = _extract_text_via_document_ai(pdf_bytes, project_id)
    logger.info(
        "Extracted %d characters from '%s'.", len(full_text), source_path
    )

    # ── Step 3: Detect document format ────────────────────────────────────
    doc_format = _detect_document_format(full_text)
    logger.info("Detected document format: '%s' for '%s'.", doc_format, source_path)

    if doc_format == "UNKNOWN":
        logger.warning(
            "Unknown document format for '%s'. Proceeding with generic extraction.",
            source_path,
        )

    # ── Step 4: LLM extraction ─────────────────────────────────────────────
    extraction = _extract_spec_via_llm(llm, full_text, doc_format, source_path)

    logger.info(
        "Extracted product '%s' | Country: %s | NIP rows: %d | Claims: %s",
        extraction.product_name,
        extraction.country_of_use,
        len(extraction.nip_rows),
        extraction.mandatory_claims,
    )

    # ── Step 5: Derive SKU ─────────────────────────────────────────────────
    product_sku = sku_override or _derive_sku(extraction, source_path)
    logger.info("Using SKU: '%s'", product_sku)

    # ── Step 6: Serialise NIP to JSON ──────────────────────────────────────
    nip_json: Optional[str] = None
    if extraction.nip_rows:
        nip_json = _nip_rows_to_json(extraction.nip_rows)
        # Validate the JSON (the Pydantic validator in ProductSpec will also catch this)
        try:
            json.loads(nip_json)
        except json.JSONDecodeError as exc:
            raise CompilerException(
                f"Generated NIP JSON is invalid for SKU '{product_sku}': {exc}"
            ) from exc
    else:
        logger.warning("No NIP rows extracted for SKU '%s'.", product_sku)

    # ── Step 7: Soft-delete old specs ─────────────────────────────────────
    _soft_delete_old_specs(bq_client, project_id, product_sku)

    # ── Step 8: Build and insert ProductSpec ──────────────────────────────
    spec_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{product_sku}::{source_path}",
        )
    )

    spec = ProductSpec(
        spec_id=spec_id,
        product_sku=product_sku,
        nip_json=nip_json,
        mandatory_claims=extraction.mandatory_claims,
        is_active=True,
        source_document_gcs=source_path,
        inserted_at=datetime.now(timezone.utc),
    )

    _insert_product_spec(bq_client, project_id, spec)
    return spec


def compile_all_specs(
    source_paths: list[str],
    project_id: str,
) -> list[ProductSpec]:
    """
    Convenience wrapper to compile multiple SRA documents in sequence.
    Continues past individual failures, logging errors without stopping the batch.

    Args:
        source_paths: List of GCS URIs or local paths to SRA PDF files.
        project_id: GCP project ID.

    Returns:
        List of successfully compiled ProductSpec objects.
    """
    results: list[ProductSpec] = []
    for path in source_paths:
        try:
            spec = compile_product_spec(path, project_id)
            results.append(spec)
        except CompilerException as exc:
            logger.error("Spec compilation failed for '%s': %s", path, exc)
    return results


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    SRA_FILES = [
        r"data/samples/Energy Drink/SRA_EnergyCan.pdf",
        r"data/samples/Kids Pack/SRA_KidsPack.pdf",
        r"data/samples/Juice/SRA_JUICE.pdf",
    ]

    specs = compile_all_specs(SRA_FILES, project_id="your-gcp-project")
    print(f"\nCompiled {len(specs)} spec(s):")
    for s in specs:
        nip = json.loads(s.nip_json) if s.nip_json else {}
        print(f"  SKU={s.product_sku} | NIP keys={list(nip.keys())} | Claims={s.mandatory_claims}")
