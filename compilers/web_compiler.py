"""
compilers/web_compiler.py
─────────────────────────
Phase 1 — Decoupled Async Compiler: Web Scrape Rules

Responsibilities:
  1. Accept a RawWebScrapeRecord produced by the weekly crawler.
  2. Insert it into Raw_Web_Scrapes (append-only history).
  3. Query BQ for the most-recent previous record for the same source_url.
  4. Pass old + new content_markdown to Gemini 2.5 Pro for semantic diff.
  5. If diff detected → generate HITLEmailPayload and log it (mock email send).
  6. Extract all actionable compliance rules from the new markdown via
     Gemini 2.5 Pro structured output.
  7. Soft-delete (is_active=False) any previous Web_Rules rows for
     this URL, then insert the freshly extracted rules.

Design notes:
  - Deterministic uuid5 IDs → same rule content always maps to same rule_id
    (idempotent re-runs don't duplicate rows).
  - Approval flow: in production the HITL email payload is sent and an
    approval webhook triggers a second call to `activate_pending_rules()`.
    Here we mock the email and use approved_by="PENDING_HITL" so rules are
    visible but clearly flagged for human review.
  - Gemini is instructed to return English rules regardless of source language.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from google.cloud import bigquery
from langchain_google_vertexai import ChatVertexAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from schemas.bq_schemas import (
    DATASET_ID,
    TABLE_RAW_WEB_SCRAPES,
    TABLE_ACTIVE_WEB_RULES,
    get_table_ref,
)
from schemas.pydantic_models import (
    ActiveWebRule,
    Country,
    HITLEmailPayload,
    RawWebScrapeRecord,
    RuleCategory,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
GEMINI_MODEL = "gemini-2.5-pro"
GCP_LOCATION = "us-central1"
DIFF_CONFIDENCE_THRESHOLD = 0.15   # Treat as changed if similarity < (1 - threshold)
HITL_APPROVAL_EXPIRY_HOURS = 72


class CompilerException(Exception):
    """Raised when a compiler step fails unrecoverably."""


# ---------------------------------------------------------------------------
# Internal Pydantic models for structured LLM output
# ---------------------------------------------------------------------------

class _RuleExtractionItem(BaseModel):
    actionable_rule: str
    category: Optional[str] = None           # RuleCategory enum value
    reference_context: Optional[str] = None  # excerpt from source text


class _RuleExtractionResult(BaseModel):
    rules: list[_RuleExtractionItem]


class _DiffAnalysisResult(BaseModel):
    has_significant_change: bool
    change_summary: str
    added_rules: list[str]
    removed_rules: list[str]
    modified_rules: list[str]


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def _build_llm(temperature: float = 0.0) -> ChatVertexAI:
    return ChatVertexAI(
        model=GEMINI_MODEL,
        location=GCP_LOCATION,
        temperature=temperature,
        max_output_tokens=8192,
    )


def _extract_rules_from_markdown(
    llm: ChatVertexAI,
    content_markdown: str,
    source_url: str,
    country: str,
) -> _RuleExtractionResult:
    """
    Use Gemini 2.5 Pro structured output to extract actionable compliance rules
    from regulatory website markdown content.
    """
    structured_llm = llm.with_structured_output(_RuleExtractionResult)

    system_msg = SystemMessage(content=(
        "You are a Senior Regulatory Compliance Analyst specialising in food and beverage "
        "labelling law. Your task is to read regulatory website content and extract ONLY "
        "concrete, actionable compliance rules that a packaging team must follow when "
        "designing product labels or packaging artwork.\n\n"
        "For each rule, you MUST also assign a category from this exact list:\n"
        "  TYPOGRAPHY        — font size, weight, formatting mandates\n"
        "  WARNINGS          — mandatory warning statements, advisory notices\n"
        "  LOGOS             — required regulatory logos, certification marks\n"
        "  INGREDIENTS_NIP   — NIP table, ingredient list, allergen declarations\n"
        "  LEGAL_LINES       — origin, manufacturer, importer, lot code, BBD format\n"
        "  STORAGE_USAGE     — storage conditions, handling, serving instructions\n"
        "  REGIONAL_TRANSLATIONS — bilingual or local-language requirements\n"
        "  CLAIMS_MARKETING  — health claims, nutrition claims, marketing copy\n\n"
        "Rules must be:\n"
        "  • Written in English regardless of the source language\n"
        "  • Specific and actionable (not vague policy statements)\n"
        "  • Each rule must be a single, self-contained sentence\n"
        "  • Exclude: website navigation text, contact details, application procedures"
    ))

    human_msg = HumanMessage(content=(
        f"Source URL: {source_url}\n"
        f"Target Country: {country}\n\n"
        f"Regulatory Content (Markdown):\n\n{content_markdown[:15000]}"
    ))

    try:
        result: _RuleExtractionResult = structured_llm.invoke([system_msg, human_msg])
        return result
    except Exception as exc:
        raise CompilerException(
            f"Gemini rule extraction failed for {source_url}: {exc}"
        ) from exc


def _detect_diff(
    llm: ChatVertexAI,
    previous_markdown: str,
    new_markdown: str,
    source_url: str,
) -> _DiffAnalysisResult:
    """
    Use Gemini 2.5 Pro to semantically compare two versions of regulatory content.
    Returns a structured diff result.
    """
    structured_llm = llm.with_structured_output(_DiffAnalysisResult)

    system_msg = SystemMessage(content=(
        "You are a Regulatory Change Analyst. Compare two versions of a regulatory "
        "website's content and identify any changes that affect food and beverage "
        "packaging compliance requirements. "
        "Ignore changes in formatting, navigation menus, contact details, or "
        "administrative boilerplate. Focus only on substantive regulatory changes."
    ))

    human_msg = HumanMessage(content=(
        f"Source URL: {source_url}\n\n"
        f"=== PREVIOUS VERSION ===\n{previous_markdown[:6000]}\n\n"
        f"=== NEW VERSION ===\n{new_markdown[:6000]}"
    ))

    try:
        result: _DiffAnalysisResult = structured_llm.invoke([system_msg, human_msg])
        return result
    except Exception as exc:
        raise CompilerException(
            f"Gemini diff analysis failed for {source_url}: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# BigQuery helpers
# ---------------------------------------------------------------------------

def _insert_raw_scrape(
    bq_client: bigquery.Client,
    project_id: str,
    record: RawWebScrapeRecord,
) -> None:
    """Insert a single raw scrape record into Raw_Web_Scrapes (append-only)."""
    table_ref = get_table_ref(project_id, TABLE_RAW_WEB_SCRAPES)
    row = {
        "scrape_id": record.scrape_id,
        "scrape_batch_id": record.scrape_batch_id,
        "source_url": record.source_url,
        "agency": record.agency,
        "timestamp": record.timestamp.isoformat(),
        "parent": record.parent,
        "title": record.title,
        "content_markdown": record.content_markdown,
        "metadata": record.metadata,
        "image_src": record.image_src,
        "image_ref": record.image_ref,
        "country": record.country.value,
        "language": record.language,
        "version": record.version,
    }
    errors = bq_client.insert_rows_json(table_ref, [row])
    if errors:
        raise CompilerException(
            f"BQ insert into {TABLE_RAW_WEB_SCRAPES} failed: {errors}"
        )
    logger.info("Inserted raw scrape record %s → %s", record.scrape_id, table_ref)


def _get_previous_scrape(
    bq_client: bigquery.Client,
    project_id: str,
    source_url: str,
    current_scrape_id: str,
) -> Optional[dict]:
    """
    Return the most recent Raw_Web_Scrapes record for source_url,
    excluding the record we just inserted.
    """
    query = f"""
        SELECT scrape_id, content_markdown, scrape_batch_id, timestamp
        FROM `{project_id}.{DATASET_ID}.{TABLE_RAW_WEB_SCRAPES}`
        WHERE source_url = @source_url
          AND scrape_id != @current_scrape_id
        ORDER BY timestamp DESC
        LIMIT 1
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("source_url", "STRING", source_url),
            bigquery.ScalarQueryParameter(
                "current_scrape_id", "STRING", current_scrape_id
            ),
        ]
    )
    results = list(bq_client.query(query, job_config=job_config).result())
    return dict(results[0]) if results else None


def _soft_delete_old_rules(
    bq_client: bigquery.Client,
    project_id: str,
    source_url: str,
) -> int:
    """
    Mark all currently-active rules for source_url as is_active=False.
    Returns the count of rows soft-deleted.
    """
    query = f"""
        UPDATE `{project_id}.{DATASET_ID}.{TABLE_ACTIVE_WEB_RULES}`
        SET is_active = FALSE
        WHERE source_url = @source_url
          AND is_active = TRUE
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("source_url", "STRING", source_url),
        ]
    )
    job = bq_client.query(query, job_config=job_config)
    job.result()
    affected = job.num_dml_affected_rows or 0
    logger.info(
        "Soft-deleted %d active rule(s) for URL: %s", affected, source_url
    )
    return affected


def _insert_active_web_rules(
    bq_client: bigquery.Client,
    project_id: str,
    rules: list[ActiveWebRule],
) -> None:
    """Batch-insert new active web rules."""
    if not rules:
        logger.warning("No rules to insert.")
        return

    table_ref = get_table_ref(project_id, TABLE_ACTIVE_WEB_RULES)
    rows = [
        {
            "rule_id": r.rule_id,
            "source_url": r.source_url,
            "source_scrape_id": r.source_scrape_id,
            "country": r.country.value,
            "actionable_rule": r.actionable_rule,
            "category": r.category.value if r.category else None,
            "reference_image_gcs": r.reference_image_gcs,
            "is_active": r.is_active,
            "approved_by": r.approved_by,
            "approval_timestamp": (
                r.approval_timestamp.isoformat() if r.approval_timestamp else None
            ),
            "inserted_at": r.inserted_at.isoformat(),
        }
        for r in rules
    ]
    errors = bq_client.insert_rows_json(table_ref, rows)
    if errors:
        raise CompilerException(
            f"BQ insert into {TABLE_ACTIVE_WEB_RULES} failed: {errors}"
        )
    logger.info("Inserted %d rule(s) into %s", len(rules), table_ref)


# ---------------------------------------------------------------------------
# HITL mock email
# ---------------------------------------------------------------------------

def _send_hitl_notification(payload: HITLEmailPayload) -> None:
    """
    Mock email send — logs the HITL payload to stdout in production-ready JSON.
    Replace this function body with SendGrid / Cloud Tasks / Pub/Sub call.
    """
    logger.warning("=== HITL APPROVAL REQUIRED ===")
    logger.warning(
        "Regulatory change detected for %s (%s)",
        payload.source_url,
        payload.country.value,
    )
    print(
        json.dumps(
            {
                "event": "HITL_APPROVAL_REQUIRED",
                "scrape_id": payload.scrape_id,
                "country": payload.country.value,
                "source_url": payload.source_url,
                "previous_rule": payload.previous_rule,
                "proposed_rule": payload.proposed_rule,
                "diff_summary": payload.diff_summary,
                "approval_token": payload.approval_token,
                "expires_at": payload.expires_at.isoformat(),
            },
            indent=2,
        )
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compile_web_scrape(
    record: RawWebScrapeRecord,
    project_id: str,
    require_hitl_approval: bool = False,
) -> list[ActiveWebRule]:
    """
    Full compiler pipeline for a single web scrape record.

    Args:
        record: The newly scraped record from the weekly crawler.
        project_id: GCP project ID (e.g. "your-gcp-project").
        require_hitl_approval: If True, rules are inserted with
            approved_by="PENDING_HITL" and is_active=True but marked pending.
            In production, set to True and wire up the approval webhook.

    Returns:
        List of ActiveWebRule objects that were inserted into BQ.

    Raises:
        CompilerException: On any unrecoverable error.
    """
    bq_client = bigquery.Client(project=project_id)
    llm = _build_llm()

    # ── Step 1: Persist the raw scrape record ──────────────────────────────
    _insert_raw_scrape(bq_client, project_id, record)

    # ── Step 2: Look up previous version for diff ──────────────────────────
    previous = _get_previous_scrape(
        bq_client, project_id, record.source_url, record.scrape_id
    )

    hitl_payloads: list[HITLEmailPayload] = []

    if previous and previous.get("content_markdown") and record.content_markdown:
        logger.info(
            "Previous scrape found (%s). Running diff analysis.",
            previous["scrape_batch_id"],
        )
        diff = _detect_diff(
            llm,
            previous_markdown=previous["content_markdown"],
            new_markdown=record.content_markdown,
            source_url=record.source_url,
        )

        if diff.has_significant_change:
            logger.warning(
                "Regulatory change detected for %s: %s",
                record.source_url,
                diff.change_summary,
            )
            # Generate one HITL payload per detected change
            for changed_rule in (diff.added_rules + diff.modified_rules):
                payload = HITLEmailPayload(
                    scrape_id=record.scrape_id,
                    country=record.country,
                    source_url=record.source_url,
                    previous_rule=None,  # Filled per-rule in production
                    proposed_rule=changed_rule,
                    diff_summary=diff.change_summary,
                    approval_token=str(uuid.uuid4()),
                    expires_at=datetime.now(timezone.utc).replace(
                        hour=0, minute=0, second=0
                    ).replace(
                        day=datetime.now(timezone.utc).day + HITL_APPROVAL_EXPIRY_HOURS // 24
                    ),
                )
                hitl_payloads.append(payload)
                _send_hitl_notification(payload)
        else:
            logger.info("No significant regulatory changes detected.")
    else:
        logger.info(
            "No previous scrape found for %s — treating as first-time compilation.",
            record.source_url,
        )

    # ── Step 3: Extract actionable rules from new content ─────────────────
    if not record.content_markdown:
        logger.warning("No content_markdown in record %s — skipping rule extraction.", record.scrape_id)
        return []

    extraction = _extract_rules_from_markdown(
        llm, record.content_markdown, record.source_url, record.country.value
    )
    logger.info(
        "Extracted %d rules from %s", len(extraction.rules), record.source_url
    )

    # ── Step 4: Soft-delete previous active rules ─────────────────────────
    _soft_delete_old_rules(bq_client, project_id, record.source_url)

    # ── Step 5: Build ActiveWebRule objects with deterministic IDs ─────────
    now = datetime.now(timezone.utc)
    new_rules: list[ActiveWebRule] = []

    for item in extraction.rules:
        # Deterministic uuid5: same rule text + country → same ID
        rule_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{record.country.value}::{record.source_url}::{item.actionable_rule}",
            )
        )
        # Coerce category string to enum (None if unrecognised)
        category_enum: Optional[RuleCategory] = None
        if item.category:
            try:
                category_enum = RuleCategory(item.category.upper())
            except ValueError:
                logger.warning(
                    "Unrecognised category '%s' for rule — storing as None.", item.category
                )

        rule = ActiveWebRule(
            rule_id=rule_id,
            source_url=record.source_url,
            source_scrape_id=record.scrape_id,
            country=record.country,
            actionable_rule=item.actionable_rule,
            category=category_enum,
            reference_image_gcs=None,
            is_active=True,
            approved_by="PENDING_HITL" if (require_hitl_approval and hitl_payloads) else "AUTO_APPROVED",
            approval_timestamp=None if (require_hitl_approval and hitl_payloads) else now,
            inserted_at=now,
        )
        new_rules.append(rule)

    # ── Step 6: Insert new rules ───────────────────────────────────────────
    _insert_active_web_rules(bq_client, project_id, new_rules)

    return new_rules


def activate_pending_rules(
    approval_token: str,
    approver_email: str,
    project_id: str,
) -> int:
    """
    HITL approval webhook handler.
    Called by the approval endpoint when an FMCG Client user accepts a HITL notification.
    Updates all PENDING_HITL rules associated with the approval token to
    approved_by=approver_email and approval_timestamp=now.

    In production, the approval_token would be stored per-rule and used
    as the lookup key. This is a simplified implementation.

    Returns:
        Number of rules activated.
    """
    bq_client = bigquery.Client(project=project_id)
    now = datetime.now(timezone.utc).isoformat()

    query = f"""
        UPDATE `{project_id}.{DATASET_ID}.{TABLE_ACTIVE_WEB_RULES}`
        SET approved_by = @approver_email,
            approval_timestamp = @now
        WHERE approved_by = 'PENDING_HITL'
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("approver_email", "STRING", approver_email),
            bigquery.ScalarQueryParameter("now", "STRING", now),
        ]
    )
    job = bq_client.query(query, job_config=job_config)
    job.result()
    activated = job.num_dml_affected_rows or 0
    logger.info("Activated %d pending rule(s) for approver %s", activated, approver_email)
    return activated


if __name__ == "__main__":
    # Quick smoke test with a synthetic record
    import sys
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    test_record = RawWebScrapeRecord(
        scrape_id=str(uuid.uuid5(uuid.NAMESPACE_URL, "test-sg-2026-W15")),
        scrape_batch_id="2026-W15-SG",
        source_url="https://www.hpb.gov.sg/food-drink/guidelines",
        agency="HPB",
        timestamp=datetime.now(timezone.utc),
        country=Country.SG,
        content_markdown=(
            "## Nutri-Grade Labelling Requirements\n\n"
            "All pre-packaged beverages sold in Singapore must display the Nutri-Grade "
            "label on the front of pack. Beverages with more than 10g of sugar per 100ml "
            "are classified as Grade D and cannot be advertised in Singapore."
        ),
        language="en",
    )

    result = compile_web_scrape(test_record, project_id="your-gcp-project")
    print(f"\nCompiled {len(result)} rule(s).")
