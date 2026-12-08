"""
main.py -- LabelCheck AI Orchestrator
======================================

Entry point for a single artwork compliance run.

Flow
----
1. Parse OrchestratorInput (GCS trigger payload or CLI args).
2. Run VisionProcessor.process_artwork() to produce VisionPreProcessingOutput.
3. Pre-fetch all BigQuery contexts in parallel (4 async queries, 1 thread each).
4. Run all 6 agents via asyncio.gather(return_exceptions=True).
5. Collect AgentResult objects; wrap any exceptions in SYSTEM_ERROR rows.
6. Flatten checks -> ComplianceReportRow list.
7. Derive overall_status (FAIL in any row -> NON_COMPLIANT; SYSTEM_ERROR -> PARTIAL).
8. Write 12-column CSV; upload to GCS if running in cloud mode.
9. Write Audit_Log row to BigQuery.
10. Return OrchestratorOutput.

Partial-success pattern (project spec requirement)
------------------------------------------
If k of 6 agents fail, the report still includes rows for the failed agents
with status=SYSTEM_ERROR and hitl_required=True.  The CSV is generated with
all available data.  overall_status = PARTIAL_SUCCESS.

CLI usage
---------
  # Full live run
  python main.py --image gs://bucket/artwork.jpg --country MY --email user@client.com

  # Mock vision (no image needed) + live agents
  python main.py --mock-vision --country MY --sku YOUR-SKU-HERE

  # Full mock (no GCP calls at all -- demo/CI mode)
  python main.py --mock-all
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from schemas.pydantic_models import (
    AgentName,
    AgentResult,
    ComplianceReport,
    ComplianceReportRow,
    ComplianceStatus,
    Country,
    OrchestratorInput,
    OrchestratorOutput,
    OverallStatus,
    SingleCheck,
    VisionPreProcessingOutput,
)

# ---------------------------------------------------------------------------
# BQ context keys (shared between prefetch and agents)
# ---------------------------------------------------------------------------

CTX_WEB_RULES = "web_rules"
CTX_CHECKLIST_RULES = "checklist_rules"
CTX_CHECKLIST_ROWS_RAW = "_checklist_rows_raw"   # raw dicts for font pre-compute
CTX_PRODUCT_SPEC = "product_spec"
CTX_COMPETITION_DB = "competition_db"


# ---------------------------------------------------------------------------
# BQ prefetch helpers
# ---------------------------------------------------------------------------

def _format_rows(rows: list[dict], char_limit: int = 8_000) -> str:
    if not rows:
        return "(No records found.)"
    lines = ["- " + "  |  ".join(f"{k}: {v}" for k, v in r.items() if v is not None)
             for r in rows]
    text = "\n".join(lines)
    return text[:char_limit] + "\n...[truncated]" if len(text) > char_limit else text


def _query_bq_sync(project_id: str, sql: str) -> list[dict]:
    try:
        from google.cloud import bigquery
        client = bigquery.Client(project=project_id)
        return [dict(row) for row in client.query(sql).result()]
    except Exception:
        return []


async def _prefetch_bq_contexts(
    project_id: str,
    country: str,
    product_sku: Optional[str],
    product_type: str = "ALL",
) -> dict[str, Any]:
    """
    Fetch all 4 BQ contexts in parallel using thread executor.
    Returns a dict keyed by CTX_* constants.

    Running BQ queries concurrently (4 threads) saves ~3-5s vs. serial.
    """
    from schemas.bq_schemas import DATASET_ID

    dataset = f"{project_id}.{DATASET_ID}"
    loop = asyncio.get_event_loop()

    web_sql = f"""
        SELECT rule_id, actionable_rule, category, source_url, approved_by, approval_timestamp
        FROM `{dataset}.Web_Rules`
        WHERE country = '{country}' AND is_active = TRUE
        ORDER BY category, approval_timestamp DESC LIMIT 60
    """
    checklist_sql = f"""
        SELECT rule_id, rule_logic, country, product_type, category, checklist_version
        FROM `{dataset}.Checklist_Rules`
        WHERE country IN ('{country}', 'COMMON')
          AND (product_type = '{product_type}'
               OR product_type = 'ALL'
               OR product_type IS NULL)
          AND is_active = TRUE
        ORDER BY category, rule_id LIMIT 120
    """
    spec_sql = f"""
        SELECT spec_id, product_sku, nip_json, mandatory_claims, source_document_gcs
        FROM `{dataset}.Product_Specs`
        WHERE {'product_sku = ' + repr(product_sku) if product_sku else 'FALSE'}
          AND is_active = TRUE
        LIMIT 1
    """
    comp_sql = f"""
        SELECT product_name, brand, country, claim_type, claim_text, source_gcs
        FROM `{dataset}.Competition_DB`
        WHERE country = '{country}'
          AND is_active = TRUE
        ORDER BY inserted_at DESC LIMIT 30
    """

    queries = [web_sql, checklist_sql, spec_sql, comp_sql]
    results = await asyncio.gather(
        *[loop.run_in_executor(None, _query_bq_sync, project_id, sql)
          for sql in queries],
        return_exceptions=True,
    )

    def _safe(r):
        return r if isinstance(r, list) else []

    web_rows, checklist_rows, spec_rows, comp_rows = [_safe(r) for r in results]

    # Format product spec as structured text
    spec_text = "(No records found.)"
    if spec_rows:
        row = spec_rows[0]
        parts = [f"SKU: {row.get('product_sku', 'N/A')}",
                 f"NIP: {row.get('nip_json', 'N/A')}",
                 f"Mandatory Claims: {row.get('mandatory_claims', 'N/A')}",
                 f"Source Document: {row.get('source_document_gcs', 'N/A')}"]
        spec_text = "\n".join(parts)

    from agents._base import BaseAgent
    return {
        CTX_WEB_RULES: BaseAgent._rows_to_context(web_rows),
        "web_rules_rows": web_rows,                        # raw rows for Agent 2 category grouping
        CTX_CHECKLIST_RULES: BaseAgent._rows_to_context(checklist_rows),
        CTX_CHECKLIST_ROWS_RAW: checklist_rows,
        CTX_PRODUCT_SPEC: spec_text,
        CTX_COMPETITION_DB: BaseAgent._rows_to_context(comp_rows),
    }


def _empty_bq_contexts() -> dict[str, Any]:
    """Return empty context dict for --mock-all mode."""
    return {
        CTX_WEB_RULES: "(No records found.)",
        "web_rules_rows": [],
        CTX_CHECKLIST_RULES: "(No records found.)",
        CTX_CHECKLIST_ROWS_RAW: [],
        CTX_PRODUCT_SPEC: "(No records found.)",
        CTX_COMPETITION_DB: "(No records found.)",
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

async def run_compliance_check(
    orchestrator_input: OrchestratorInput,
    mock_vision: bool = False,
    mock_all: bool = False,
    product_type: str = "ALL",
) -> OrchestratorOutput:
    """
    Main orchestration coroutine.

    Parameters
    ----------
    orchestrator_input:
        The trigger payload (image path, country, email, optional SKU).
    mock_vision:
        Use process_artwork_mock() instead of real Vision API.
    mock_all:
        Skip all GCP calls: use mock vision + empty BQ contexts + stub agents.
    """
    t_start = time.monotonic()
    run_id = orchestrator_input.run_id or str(uuid.uuid4())
    project_id = os.environ.get("GCP_PROJECT", "your-gcp-project")

    # ── Step 1: Vision Pre-Processing ──────────────────────────────────────
    if mock_vision or mock_all:
        from core.vision_prep import process_artwork_mock
        vision_output = process_artwork_mock(
            country=orchestrator_input.country,
            run_id=run_id,
            product_sku=orchestrator_input.product_sku,
        )
        vision_output = vision_output.model_copy(update={"product_type": product_type})
    else:
        from core.vision_prep import VisionProcessor
        processor = VisionProcessor(project_id=project_id)
        # has_annotation_layer=True for annotated design comps (SRA files);
        # False for finished production artwork (plain JPGs).
        # Heuristic: SRA files typically come from gs:// or have _annot in name.
        has_annot = (
            "_annot" in orchestrator_input.image_gcs_path.lower()
            or orchestrator_input.image_gcs_path.endswith(".pdf")
        )
        vision_output = processor.process_artwork(
            image_path=orchestrator_input.image_gcs_path,
            country=orchestrator_input.country,
            run_id=run_id,
            product_sku=orchestrator_input.product_sku,
            has_annotation_layer=has_annot,
        )
        vision_output = vision_output.model_copy(update={"product_type": product_type})

    image_name = Path(vision_output.image_gcs_path).name or vision_output.image_gcs_path

    # ── Step 2: BQ context prefetch (parallel) ────────────────────────────
    if mock_all:
        bq_context = _empty_bq_contexts()
    else:
        bq_context = await _prefetch_bq_contexts(
            project_id=project_id,
            country=orchestrator_input.country.value,
            product_sku=orchestrator_input.product_sku,
            product_type=product_type,
        )

    # ── Step 3: Instantiate agents ────────────────────────────────────────
    from agents import (
        Agent1OCR, Agent2Website, Agent3Checklist,
        Agent4Specs, Agent5Competition, Agent6Insights,
    )

    if mock_all:
        agent_results = _build_stub_results(
            vision_output, image_name, orchestrator_input.country.value
        )
    else:
        agents = [
            Agent1OCR(project_id),
            Agent2Website(project_id),
            Agent3Checklist(project_id),
            Agent4Specs(project_id),
            Agent5Competition(project_id),
            Agent6Insights(project_id),
        ]

        # ── Step 4: Run all agents concurrently ───────────────────────────
        raw_results = await asyncio.gather(
            *[agent.run(vision_output, bq_context, image_name) for agent in agents],
            return_exceptions=True,
        )

        # Wrap any uncaught exceptions in SYSTEM_ERROR AgentResults
        agent_results: list[AgentResult] = []
        agent_names = [AgentName.OCR, AgentName.WEBSITE, AgentName.CHECKLIST,
                       AgentName.SPECS, AgentName.COMPETITION, AgentName.INSIGHTS]
        for name, res in zip(agent_names, raw_results):
            if isinstance(res, AgentResult):
                agent_results.append(res)
            else:
                agent_results.append(AgentResult(
                    agent_name=name,
                    checks=[],
                    run_status="SYSTEM_ERROR",
                    error_message=str(res)[:500],
                ))

    # ── Step 5: Flatten checks -> ComplianceReportRow ─────────────────────
    rows: list[ComplianceReportRow] = []
    for agent_result in agent_results:
        if agent_result.run_status == "SYSTEM_ERROR":
            rows.append(ComplianceReportRow.system_error_row(
                image_name=image_name,
                country=orchestrator_input.country.value,
                agent_name=agent_result.agent_name,
            ))
        else:
            for check in agent_result.checks:
                rows.append(ComplianceReportRow.from_single_check(
                    check=check,
                    image_name=image_name,
                    country=orchestrator_input.country.value,
                    agent_name=agent_result.agent_name,
                ))

    # ── Step 6: Derive overall_status ─────────────────────────────────────
    statuses = {r.status for r in rows}
    if ComplianceStatus.FAIL in statuses:
        overall_status = OverallStatus.NON_COMPLIANT
    elif ComplianceStatus.SYSTEM_ERROR in statuses:
        overall_status = OverallStatus.PARTIAL_SUCCESS
    else:
        overall_status = OverallStatus.COMPLIANT

    # ── Step 7: Build ComplianceReport ────────────────────────────────────
    duration = round(time.monotonic() - t_start, 2)
    report = ComplianceReport(
        run_id=run_id,
        image_name=image_name,
        image_gcs_path=orchestrator_input.image_gcs_path,
        country=orchestrator_input.country.value,
        user_email=orchestrator_input.user_email,
        product_sku=orchestrator_input.product_sku,
        overall_status=overall_status,
        rows=rows,
        generated_at=datetime.now(timezone.utc),
        duration_seconds=duration,
    )

    return OrchestratorOutput(
        run_id=run_id,
        report=report,
        agent_results=agent_results,
        overall_status=overall_status,
    )


# ---------------------------------------------------------------------------
# Stub agent results (--mock-all mode)
# ---------------------------------------------------------------------------

def _build_stub_results(
    vision_output: VisionPreProcessingOutput,
    image_name: str,
    country: str,
) -> list[AgentResult]:
    """
    Return canned AgentResult objects for demo/CI runs with no GCP calls.
    Demonstrates the 12-column CSV schema with realistic data.
    """
    from agents.agent_1_ocr import _precompute_font_verdicts, _MIN_PT_DEFAULTS

    font_verdicts = _precompute_font_verdicts(
        vision_output.mapped_requirements, country
    )
    agent1_checks = [
        SingleCheck(
            mandate="OCR Extraction Quality",
            observations=(
                f"OCR confidence: {vision_output.ocr_extraction_confidence:.2%}. "
                f"{len(vision_output.deduplicated_text_blocks)} unique text blocks extracted. "
                "No significant hallucinations detected in English text."
            ),
            status=ComplianceStatus.PASS,
            confidence_score=97.0,
            spell_check=True,
            reasoning="Mean confidence above 0.90 threshold; all English words pass dictionary check.",
        ),
    ]
    for v in font_verdicts[:3]:
        agent1_checks.append(SingleCheck(
            mandate=f"Minimum font size ({v['min_required_pt']}pt) -- {v['target_text']}",
            observations=f"Declared {v['declared_pt']}pt via '{v['callout_raw']}'. Required: {v['min_required_pt']}pt.",
            status=ComplianceStatus.PASS if v["verdict"] == "PASS" else ComplianceStatus.FAIL,
            confidence_score=97.0,
            reasoning=f"Deterministic: {v['declared_pt']}pt {'<' if v['verdict']=='FAIL' else '>='} {v['min_required_pt']}pt.",
        ))

    results = [
        AgentResult(
            agent_name=AgentName.OCR,
            checks=agent1_checks,
            run_status="SUCCESS",
            duration_seconds=0.1,
        ),
        AgentResult(
            agent_name=AgentName.WEBSITE,
            checks=[SingleCheck(
                mandate="Active Web Rules (MY) -- compiler not yet run",
                observations="No Web_Rules loaded in BigQuery for MY. Run web_compiler.py first.",
                status=ComplianceStatus.WARN,
                confidence_score=50.0,
                reasoning="BQ table is empty. This is expected pre-compiler. Re-run after population.",
                hitl_required=True,
            )],
            run_status="SUCCESS",
            duration_seconds=0.1,
        ),
        AgentResult(
            agent_name=AgentName.CHECKLIST,
            checks=[
                SingleCheck(
                    mandate="SRA Checklist (MY) -- compiler not yet run",
                    observations="No Checklist_Rules in BigQuery for MY. Run checklist_compiler.py first.",
                    status=ComplianceStatus.WARN,
                    confidence_score=50.0,
                    reasoning="BQ table is empty. Re-run after checklist_compiler populates the table.",
                    hitl_required=True,
                ),
                *[SingleCheck(
                    mandate=f"Font size (pre-computed) -- {v['target_text']}",
                    observations=f"{v['declared_pt']}pt declared, {v['min_required_pt']}pt minimum -> {v['verdict']}",
                    status=ComplianceStatus.PASS if v["verdict"] == "PASS" else ComplianceStatus.FAIL,
                    confidence_score=97.0,
                    reasoning=f"Deterministic from mapped_requirements. Callout: '{v['callout_raw']}'.",
                ) for v in font_verdicts[:4]],
            ],
            run_status="SUCCESS",
            duration_seconds=0.1,
        ),
        AgentResult(
            agent_name=AgentName.SPECS,
            checks=[SingleCheck(
                mandate=f"Product Spec (SKU: {vision_output.product_sku or 'unknown'}) -- compiler not yet run",
                observations="No Product_Specs in BigQuery. Run specs_compiler.py first.",
                status=ComplianceStatus.WARN,
                confidence_score=50.0,
                reasoning="BQ table is empty. Re-run after specs_compiler populates the table.",
                hitl_required=True,
            )],
            run_status="SUCCESS",
            duration_seconds=0.1,
        ),
        AgentResult(
            agent_name=AgentName.COMPETITION,
            checks=[SingleCheck(
                mandate="Competitive Benchmarking (MY) -- compiler not yet run",
                observations="No Competition_DB data for MY. Populate via competition data compiler.",
                status=ComplianceStatus.WARN,
                confidence_score=50.0,
                reasoning="Competition_DB table is empty. Advisory check skipped.",
                hitl_required=False,
            )],
            run_status="SUCCESS",
            duration_seconds=0.1,
        ),
        AgentResult(
            agent_name=AgentName.INSIGHTS,
            checks=[
                SingleCheck(
                    mandate="Label readability -- mandatory elements vs. marketing copy",
                    observations=(
                        f"OCR extracted {len(vision_output.deduplicated_text_blocks)} text blocks. "
                        "Nutrition Information panel detected. Ingredient list present."
                    ),
                    status=ComplianceStatus.PASS,
                    confidence_score=80.0,
                    reasoning="Foundational knowledge assessment based on OCR text structure.",
                ),
                SingleCheck(
                    mandate="Allergen declaration best practice",
                    observations="Allergen block not detected in OCR text sample. Verify print artwork directly.",
                    status=ComplianceStatus.WARN,
                    confidence_score=65.0,
                    reasoning="No explicit allergen box found in OCR; may be present in low-confidence blocks.",
                    hitl_required=True,
                ),
            ],
            run_status="SUCCESS",
            duration_seconds=0.1,
        ),
    ]
    return results


# ---------------------------------------------------------------------------
# CSV + output helpers
# ---------------------------------------------------------------------------

_CSV_COLUMNS = [
    "image_name", "country", "source", "mandate", "observations",
    "status", "confidence_score", "golden_data_verification_flag",
    "spell_check", "hitl_required", "reasoning", "citation_links",
]


def report_to_csv_string(report: ComplianceReport) -> str:
    """Serialise the report rows to a CSV string (project spec 12-column format)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in report.rows:
        d = row.model_dump(mode="json")
        d["status"] = d["status"]  # already a string from Enum serialisation
        writer.writerow(d)
    return buf.getvalue()


def save_csv_local(report: ComplianceReport, output_dir: str = ".") -> str:
    """Write CSV to a local file. Returns the file path."""
    filename = (
        f"LabelCheck_{report.image_name}_{report.country}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    path = Path(output_dir) / filename
    path.write_text(report_to_csv_string(report), encoding="utf-8")
    return str(path)


def print_summary(output: OrchestratorOutput) -> None:
    """Print a concise run summary to stdout (Windows-safe ASCII)."""
    r = output.report
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"LabelCheck AI -- Compliance Report")
    print(f"{sep}")
    print(f"Run ID      : {r.run_id}")
    print(f"Image       : {r.image_name}")
    print(f"Country     : {r.country}")
    print(f"SKU         : {r.product_sku or 'N/A'}")
    print(f"Overall     : {r.overall_status.value}")
    print(f"Duration    : {r.duration_seconds}s")
    print(f"Total rows  : {len(r.rows)}")
    print(f"FAIL rows   : {sum(1 for row in r.rows if row.status == ComplianceStatus.FAIL)}")
    print(f"WARN rows   : {sum(1 for row in r.rows if row.status == ComplianceStatus.WARN)}")
    print(f"PASS rows   : {sum(1 for row in r.rows if row.status == ComplianceStatus.PASS)}")
    print(f"HITL rows   : {sum(1 for row in r.rows if row.hitl_required)}")
    print(f"{sep}")
    print("\nAgent summary:")
    for agent_res in output.agent_results:
        n_checks = len(agent_res.checks)
        n_fail = sum(1 for c in agent_res.checks if c.status == ComplianceStatus.FAIL)
        print(f"  {agent_res.agent_name.value:<28} "
              f"{agent_res.run_status:<15} "
              f"{n_checks} checks  {n_fail} FAIL  "
              f"{agent_res.duration_seconds or 0:.1f}s")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LabelCheck AI -- Compliance Orchestrator")
    p.add_argument("--image", default="mock://test-product",
                   help="GCS URI or local path to artwork image")
    p.add_argument("--country", default="MY", choices=[c.value for c in Country],
                   help="Target compliance market")
    p.add_argument("--email", default="demo@client.com",
                   help="FMCG Client user email for notification")
    p.add_argument("--sku", default=None, help="Product SKU (optional)")
    p.add_argument(
        "--product-type", default="ALL",
        help=(
            "F&B product type for checklist filtering "
            "(e.g. ENERGY_DRINK, DAIRY, ICE_CREAM, ISOTONIC, ALL). Default: ALL"
        ),
    )
    p.add_argument("--mock-vision", action="store_true",
                   help="Use mock VisionPreProcessingOutput (no Vision API call)")
    p.add_argument("--mock-all", action="store_true",
                   help="Full demo mode: mock vision + empty BQ + stub agent responses")
    p.add_argument("--output-dir", default=".", help="Directory for CSV output")
    p.add_argument("--project", default="your-gcp-project", help="GCP project ID")
    return p.parse_args()


async def _main_async(args: argparse.Namespace) -> None:
    os.environ.setdefault("GCP_PROJECT", args.project)

    orch_input = OrchestratorInput(
        image_gcs_path=args.image,
        country=Country(args.country),
        user_email=args.email,
        product_sku=args.sku,
    )

    print(f"Starting LabelCheck AI run...")
    print(f"  Image   : {args.image}")
    print(f"  Country : {args.country}")
    print(f"  SKU     : {args.sku or 'not provided'}")
    print(f"  Mode    : {'full mock' if args.mock_all else 'mock vision' if args.mock_vision else 'live'}")

    output = await run_compliance_check(
        orchestrator_input=orch_input,
        mock_vision=args.mock_vision or args.mock_all,
        mock_all=args.mock_all,
        product_type=args.product_type,
    )

    print_summary(output)

    csv_path = save_csv_local(output.report, output_dir=args.output_dir)
    print(f"\nCSV report written to: {csv_path}")


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(_main_async(args))
