"""
BigQuery table schema definitions for LabelCheck AI.

Each table is defined as a list of google.cloud.bigquery.SchemaField objects.
Table name constants and a factory helper are also exported for use by compilers
and the orchestrator.

Design decisions:
- nip_json stored as STRING (JSON-serialised) for LangChain/Gemini compatibility.
- mandatory_claims stored as REPEATED STRING for clean UNNEST() queries.
- Rule IDs use deterministic uuid5 so the same content always maps to the same ID.
- scrape_batch_id format: "YYYY-WWW-<COUNTRY>" (e.g. "2026-W15-SG").
- Checklist_Rules supports soft-delete via is_active; old rows are never purged.
- Web_Rules carries full HITL audit trail (approved_by / approval_timestamp).
"""

from google.cloud import bigquery

# ---------------------------------------------------------------------------
# Dataset / project constants
# ---------------------------------------------------------------------------
DATASET_ID = "labelcheck_ai"

# ---------------------------------------------------------------------------
# Table name constants
# ---------------------------------------------------------------------------
TABLE_RAW_WEB_SCRAPES = "Raw_Web_Scrapes"
TABLE_ACTIVE_WEB_RULES = "Web_Rules"
TABLE_SRA_CHECKLIST_RULES = "Checklist_Rules"
TABLE_PRODUCT_SPECS = "Product_Specs"
TABLE_COMPETITION_DB = "Competition_DB"
TABLE_AUDIT_LOG = "Audit_Log"

# ---------------------------------------------------------------------------
# 1. Raw_Web_Scrapes
#    Append-only raw dump of every weekly scrape run, keyed by scrape_batch_id.
#    Never overwritten — historical records are preserved per project spec requirement.
# ---------------------------------------------------------------------------
RAW_WEB_SCRAPES_SCHEMA: list[bigquery.SchemaField] = [
    bigquery.SchemaField(
        "scrape_id", "STRING", mode="REQUIRED",
        description="Deterministic uuid5 of (source_url + scrape_batch_id)."
    ),
    bigquery.SchemaField(
        "scrape_batch_id", "STRING", mode="REQUIRED",
        description="Weekly batch key, format: YYYY-WWW-<ISO_COUNTRY> e.g. 2026-W15-SG."
    ),
    bigquery.SchemaField(
        "source_url", "STRING", mode="REQUIRED",
        description="Canonical URL of the scraped regulatory page."
    ),
    bigquery.SchemaField(
        "agency", "STRING", mode="NULLABLE",
        description="Regulatory agency name (e.g. SFA, MOH-MY, FDA-TH)."
    ),
    bigquery.SchemaField(
        "timestamp", "TIMESTAMP", mode="REQUIRED",
        description="UTC timestamp when this record was inserted."
    ),
    bigquery.SchemaField(
        "parent", "STRING", mode="NULLABLE",
        description="Parent page URL from which this URL was discovered."
    ),
    bigquery.SchemaField(
        "title", "STRING", mode="NULLABLE",
        description="Page <title> or H1 heading of the scraped document."
    ),
    bigquery.SchemaField(
        "content_markdown", "STRING", mode="NULLABLE",
        description="Full page content converted to Markdown via LLM extraction."
    ),
    bigquery.SchemaField(
        "metadata", "STRING", mode="NULLABLE",
        description="JSONL metadata blob: crawl depth, HTTP status, content hash, etc."
    ),
    bigquery.SchemaField(
        "image_src", "STRING", mode="NULLABLE",
        description="Original image URL found on the scraped page."
    ),
    bigquery.SchemaField(
        "image_ref", "STRING", mode="NULLABLE",
        description="GCS path where the image was archived (gs://bucket/path/img.jpg)."
    ),
    bigquery.SchemaField(
        "country", "STRING", mode="REQUIRED",
        description="ISO 3166-1 alpha-2 country code (SG, MY, TH, KH, VN, CN)."
    ),
    bigquery.SchemaField(
        "language", "STRING", mode="NULLABLE",
        description="BCP-47 language code of the page content (en, zh, ms, th, km, vi)."
    ),
    bigquery.SchemaField(
        "version", "STRING", mode="NULLABLE",
        description="Document version string extracted from the source, if present."
    ),
]

# ---------------------------------------------------------------------------
# 2. Web_Rules
#    Actionable, Gemini-extracted rules derived from Raw_Web_Scrapes.
#    Updated only after HITL email approval — full audit trail captured here.
# ---------------------------------------------------------------------------
ACTIVE_WEB_RULES_SCHEMA: list[bigquery.SchemaField] = [
    bigquery.SchemaField(
        "rule_id", "STRING", mode="REQUIRED",
        description="Deterministic uuid5 of (country + actionable_rule text)."
    ),
    bigquery.SchemaField(
        "source_url", "STRING", mode="NULLABLE",
        description="Originating regulatory URL this rule was extracted from."
    ),
    bigquery.SchemaField(
        "source_scrape_id", "STRING", mode="NULLABLE",
        description="FK → Raw_Web_Scrapes.scrape_id. Links rule back to its raw source."
    ),
    bigquery.SchemaField(
        "country", "STRING", mode="REQUIRED",
        description="ISO 3166-1 alpha-2 country code."
    ),
    bigquery.SchemaField(
        "actionable_rule", "STRING", mode="REQUIRED",
        description="Single, LLM-extracted actionable compliance rule in English."
    ),
    bigquery.SchemaField(
        "category", "STRING", mode="NULLABLE",
        description=(
            "RuleCategory enum value for targeted batching in Agent 2. "
            "Values: TYPOGRAPHY, WARNINGS, LOGOS, INGREDIENTS_NIP, LEGAL_LINES, "
            "STORAGE_USAGE, REGIONAL_TRANSLATIONS, CLAIMS_MARKETING."
        ),
    ),
    bigquery.SchemaField(
        "reference_image_gcs", "STRING", mode="NULLABLE",
        description="GCS path to a reference image illustrating this rule, if available."
    ),
    bigquery.SchemaField(
        "is_active", "BOOLEAN", mode="REQUIRED",
        description="False = soft-deleted / superseded by a newer approved version."
    ),
    bigquery.SchemaField(
        "approved_by", "STRING", mode="NULLABLE",
        description="Email of the FMCG Client user who accepted this rule via HITL workflow."
    ),
    bigquery.SchemaField(
        "approval_timestamp", "TIMESTAMP", mode="NULLABLE",
        description="UTC timestamp when the HITL approval was recorded."
    ),
    bigquery.SchemaField(
        "inserted_at", "TIMESTAMP", mode="REQUIRED",
        description="UTC timestamp when this row was first inserted."
    ),
]

# ---------------------------------------------------------------------------
# 3. Checklist_Rules  (CHK-01 PDF source)
#    Compiled from FMCG Client's internal regulatory checklist PDFs.
#    Old versions are soft-deleted (is_active=False) — never hard-deleted.
# ---------------------------------------------------------------------------
SRA_CHECKLIST_RULES_SCHEMA: list[bigquery.SchemaField] = [
    bigquery.SchemaField(
        "rule_id", "STRING", mode="REQUIRED",
        description="Deterministic uuid5 of (country + rule_logic text)."
    ),
    bigquery.SchemaField(
        "country", "STRING", mode="REQUIRED",
        description="ISO 3166-1 alpha-2 country code this rule applies to."
    ),
    bigquery.SchemaField(
        "rule_logic", "STRING", mode="REQUIRED",
        description="LLM-extracted, human-readable rule logic from the checklist PDF."
    ),
    bigquery.SchemaField(
        "is_active", "BOOLEAN", mode="REQUIRED",
        description="False = deprecated by a newer PDF upload for the same country."
    ),
    bigquery.SchemaField(
        "checklist_version", "STRING", mode="NULLABLE",
        description="Version string parsed from the PDF filename or header (e.g. v2.1)."
    ),
    bigquery.SchemaField(
        "source_document_gcs", "STRING", mode="NULLABLE",
        description="GCS path to the source CHK-01 PDF that produced this rule."
    ),
    bigquery.SchemaField(
        "product_type", "STRING", mode="NULLABLE",
        description=(
            "F&B product type this rule applies to. "
            "ALL = applies to every product regardless of category. "
            "Other values: ISOTONIC, ENERGY_DRINK, DAIRY, ICE_CREAM, JUICE, "
            "RTD_TEA, WATER, CARBONATED_SOFT_DRINK, FLAVOURED_DRINK, SNACKS, CANNED_FOOD."
        ),
    ),
    bigquery.SchemaField(
        "category", "STRING", mode="NULLABLE",
        description=(
            "RuleCategory enum value for targeted batching in Agent 3. "
            "Values: TYPOGRAPHY, WARNINGS, LOGOS, INGREDIENTS_NIP, LEGAL_LINES, "
            "STORAGE_USAGE, REGIONAL_TRANSLATIONS, CLAIMS_MARKETING."
        ),
    ),
    bigquery.SchemaField(
        "inserted_at", "TIMESTAMP", mode="REQUIRED",
        description="UTC timestamp when this row was inserted (compiler run time)."
    ),
]

# ---------------------------------------------------------------------------
# 4. Product_Specs  (SPEC-02 PDF source)
#    One active row per product_sku. Old rows are soft-deleted on re-upload.
#    nip_json is a JSON-serialised string for LangChain/Gemini compatibility.
#    mandatory_claims is REPEATED STRING for clean UNNEST() filtering.
# ---------------------------------------------------------------------------
PRODUCT_SPECS_SCHEMA: list[bigquery.SchemaField] = [
    bigquery.SchemaField(
        "spec_id", "STRING", mode="REQUIRED",
        description="Deterministic uuid5 of (product_sku + source_document_gcs)."
    ),
    bigquery.SchemaField(
        "product_sku", "STRING", mode="REQUIRED",
        description="FMCG Client product SKU code. Format: PRODUCT-COUNTRY-VOLUME (e.g. PRODUCT-SG-325ML)."
    ),
    bigquery.SchemaField(
        "nip_json", "STRING", mode="NULLABLE",
        description=(
            "JSON-serialised Nutritional Information Panel. "
            "Keys: energy_kcal, protein_g, fat_g, carbs_g, sugars_g, sodium_mg, etc."
        ),
    ),
    bigquery.SchemaField(
        "mandatory_claims", "STRING", mode="REPEATED",
        description=(
            "Array of mandatory label claims for this SKU "
            "(e.g. ['Nutri-Grade D', 'No Added Preservatives'])."
        ),
    ),
    bigquery.SchemaField(
        "is_active", "BOOLEAN", mode="REQUIRED",
        description="False = superseded by a newer SPEC-02 upload for this SKU."
    ),
    bigquery.SchemaField(
        "source_document_gcs", "STRING", mode="NULLABLE",
        description="GCS path to the SPEC-02 PDF that produced this spec row."
    ),
    bigquery.SchemaField(
        "inserted_at", "TIMESTAMP", mode="REQUIRED",
        description="UTC timestamp when this row was inserted (compiler run time)."
    ),
]

# ---------------------------------------------------------------------------
# 5. Competition_DB
#    Compiled from competition product PDFs / documents.
#    Agent 5 (Competition Agent) queries this table at runtime.
# ---------------------------------------------------------------------------
COMPETITION_DB_SCHEMA: list[bigquery.SchemaField] = [
    bigquery.SchemaField(
        "doc_id", "STRING", mode="REQUIRED",
        description="Deterministic uuid5 of (brand + claim_text + country)."
    ),
    bigquery.SchemaField(
        "product_name", "STRING", mode="NULLABLE",
        description="Competitor product name as extracted from the source document."
    ),
    bigquery.SchemaField(
        "brand", "STRING", mode="NULLABLE",
        description="Competitor brand name."
    ),
    bigquery.SchemaField(
        "country", "STRING", mode="REQUIRED",
        description="ISO 3166-1 alpha-2 country code this competitive data applies to."
    ),
    bigquery.SchemaField(
        "claim_type", "STRING", mode="NULLABLE",
        description=(
            "Category of the claim: NUTRITIONAL, REGULATORY, MARKETING, "
            "ALLERGEN, BRANDING."
        ),
    ),
    bigquery.SchemaField(
        "claim_text", "STRING", mode="REQUIRED",
        description="The specific claim text extracted from the competitor document."
    ),
    bigquery.SchemaField(
        "source_gcs", "STRING", mode="NULLABLE",
        description="GCS path to the source competition document (PDF/image)."
    ),
    bigquery.SchemaField(
        "is_active", "BOOLEAN", mode="REQUIRED",
        description="False = soft-deleted / replaced by a newer document upload."
    ),
    bigquery.SchemaField(
        "inserted_at", "TIMESTAMP", mode="REQUIRED",
        description="UTC timestamp when this row was inserted."
    ),
]

# ---------------------------------------------------------------------------
# 6. Audit_Log
#    One row per orchestrator run. Captures full metadata + the complete
#    JSON payload of the 12-column compliance report for traceability.
#    Append-only — never updated or deleted.
# ---------------------------------------------------------------------------
AUDIT_LOG_SCHEMA: list[bigquery.SchemaField] = [
    bigquery.SchemaField(
        "run_id", "STRING", mode="REQUIRED",
        description="uuid4 generated at orchestrator start; primary key for this run."
    ),
    bigquery.SchemaField(
        "image_gcs_path", "STRING", mode="REQUIRED",
        description="GCS URI of the artwork image that triggered this run."
    ),
    bigquery.SchemaField(
        "user_email", "STRING", mode="NULLABLE",
        description="Email of the FMCG Client user who uploaded the image."
    ),
    bigquery.SchemaField(
        "country", "STRING", mode="REQUIRED",
        description="ISO 3166-1 alpha-2 country code selected at upload."
    ),
    bigquery.SchemaField(
        "product_sku", "STRING", mode="NULLABLE",
        description="Product SKU submitted with the image, if provided."
    ),
    bigquery.SchemaField(
        "timestamp", "TIMESTAMP", mode="REQUIRED",
        description="UTC timestamp when the orchestrator run started."
    ),
    bigquery.SchemaField(
        "overall_status", "STRING", mode="NULLABLE",
        description="Aggregate result: COMPLIANT, NON_COMPLIANT, or PARTIAL_SUCCESS."
    ),
    bigquery.SchemaField(
        "csv_gcs_path", "STRING", mode="NULLABLE",
        description="GCS URI of the generated CSV compliance report."
    ),
    bigquery.SchemaField(
        "agent_statuses", "STRING", mode="NULLABLE",
        description=(
            "JSON object mapping each agent name to its run status "
            '(e.g. {"agent_1_ocr": "SUCCESS", "agent_2_website": "SYSTEM_ERROR"}).'
        ),
    ),
    bigquery.SchemaField(
        "full_report_json", "STRING", mode="NULLABLE",
        description=(
            "Full JSON-serialised list of ComplianceReportRow objects — "
            "the complete 12-column CSV payload stored for audit and replay."
        ),
    ),
    bigquery.SchemaField(
        "duration_seconds", "FLOAT", mode="NULLABLE",
        description="Wall-clock time in seconds from orchestrator start to CSV upload."
    ),
    bigquery.SchemaField(
        "error_details", "STRING", mode="NULLABLE",
        description="Stack trace or error message if the run failed entirely."
    ),
]

# ---------------------------------------------------------------------------
# Schema registry — maps table name → SchemaField list
# Used by the compiler and orchestrator to create/validate tables at startup.
# ---------------------------------------------------------------------------
ALL_SCHEMAS: dict[str, list[bigquery.SchemaField]] = {
    TABLE_RAW_WEB_SCRAPES: RAW_WEB_SCRAPES_SCHEMA,
    TABLE_ACTIVE_WEB_RULES: ACTIVE_WEB_RULES_SCHEMA,
    TABLE_SRA_CHECKLIST_RULES: SRA_CHECKLIST_RULES_SCHEMA,
    TABLE_PRODUCT_SPECS: PRODUCT_SPECS_SCHEMA,
    TABLE_COMPETITION_DB: COMPETITION_DB_SCHEMA,
    TABLE_AUDIT_LOG: AUDIT_LOG_SCHEMA,
}


def get_table_ref(project_id: str, table_name: str) -> str:
    """Return a fully-qualified BigQuery table reference string."""
    return f"{project_id}.{DATASET_ID}.{table_name}"


def ensure_tables_exist(project_id: str) -> None:
    """
    Idempotently create all LabelCheck AI tables if they do not yet exist.
    Safe to call at compiler or orchestrator startup.

    Args:
        project_id: GCP project ID (e.g. "your-gcp-project").
    """
    client = bigquery.Client(project=project_id)

    dataset_ref = bigquery.DatasetReference(project_id, DATASET_ID)
    try:
        client.get_dataset(dataset_ref)
    except Exception:
        dataset = bigquery.Dataset(dataset_ref)
        dataset.location = "asia-southeast1"
        client.create_dataset(dataset, exists_ok=True)

    for table_name, schema in ALL_SCHEMAS.items():
        table_ref = bigquery.TableReference(dataset_ref, table_name)
        table = bigquery.Table(table_ref, schema=schema)
        client.create_table(table, exists_ok=True)
