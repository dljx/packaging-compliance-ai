"""
reasoning_engine_app.py -- Vertex AI Reasoning Engine Application

Deploys LabelCheck AI as a managed Vertex AI Reasoning Engine.

Class contract (Vertex AI RE requirement)
-----------------------------------------
  __init__   : pickle-able config only (strings, ints, dicts).
               Must NOT hold references to GCP clients or LangChain objects.
  set_up()   : called once per cold start on the RE server.
               Initialize all heavy objects here (Vision, BQ, agents).
  query()    : synchronous entry point called per request.
               Bridges to async orchestration via ThreadPoolExecutor.

Deployment
----------
  See deploy_reasoning_engine.py for deployment commands.
  Local testing: python reasoning_engine_app.py

Async-inside-sync pattern
--------------------------
  Vertex AI RE runs on FastAPI, which has an active event loop.
  asyncio.run() would raise "This event loop is already running".
  Solution: run async orchestration in a NEW thread with a fresh event loop
  via concurrent.futures.ThreadPoolExecutor.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import time
from typing import Any

# ---------------------------------------------------------------------------
# Model constants (project spec specifies gemini-1.5-pro-002 as baseline;
# internal constants allow upgrading to 2.5 without redeployment)
# ---------------------------------------------------------------------------
_GEMINI_PRO_project spec = "gemini-1.5-pro-002"      # project spec baseline
_GEMINI_FLASH_LATEST = "gemini-2.5-flash"    # preferred for agents (speed)
_GEMINI_PRO_LATEST = "gemini-2.5-pro"        # preferred for compilers


class LabelCheckReasoningEngine:
    """
    Vertex AI Reasoning Engine application for FMCG Client LabelCheck AI.

    Coordinates 6 compliance agents over a packaging artwork image and
    returns a structured compliance report as a JSON-serialisable dict.

    Parameters
    ----------
    project_id : str
        GCP project ID (e.g. "your-gcp-project").
    location : str
        Vertex AI region (e.g. "us-central1").
    staging_bucket : str
        GCS bucket used for RE artefact staging (e.g. "gs://your-staging-bucket").
    agent_model : str
        Gemini model ID for runtime agents.  Defaults to gemini-2.5-flash.
    """

    def __init__(
        self,
        project_id: str,
        location: str = "us-central1",
        staging_bucket: str = "",
        agent_model: str = _GEMINI_FLASH_LATEST,
    ) -> None:
        # Only primitives here — must survive cloudpickle serialisation
        self.project_id = project_id
        self.location = location
        self.staging_bucket = staging_bucket
        self.agent_model = agent_model

        # Populated in set_up()
        self._vision_processor = None
        self._bq_client = None
        self._agents: dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    #  Reasoning Engine lifecycle                                          #
    # ------------------------------------------------------------------ #

    def set_up(self) -> None:
        """
        Called once per cold start on the Reasoning Engine server.
        Initialize all GCP clients and agent instances here.
        """
        from google.cloud import bigquery

        from agents.agent_1_ocr import Agent1OCR
        from agents.agent_2_website import Agent2Website
        from agents.agent_3_checklist import Agent3Checklist
        from agents.agent_4_specs import Agent4Specs
        from agents.agent_5_competition import Agent5Competition
        from agents.agent_6_insights import Agent6Insights
        from core.vision_prep import VisionProcessor

        self._vision_processor = VisionProcessor()
        self._bq_client = bigquery.Client(project=self.project_id)

        # Instantiate all 6 agents (they share the same project_id)
        self._agents = {
            "ocr":         Agent1OCR(self.project_id),
            "website":     Agent2Website(self.project_id),
            "checklist":   Agent3Checklist(self.project_id),
            "specs":       Agent4Specs(self.project_id),
            "competition": Agent5Competition(self.project_id),
            "insights":    Agent6Insights(self.project_id),
        }

    # ------------------------------------------------------------------ #
    #  Public query entry point (synchronous, RE requirement)             #
    # ------------------------------------------------------------------ #

    def query(
        self,
        image_gcs_uri: str,
        country: str,
        sku: str = "",
        product_type: str = "ALL",
        reviewer_email: str = "",
        has_annotation_layer: bool = False,
        run_id: str = "",
    ) -> dict[str, Any]:
        """
        Run the full 6-agent compliance check and return a JSON-serialisable
        compliance report dict.

        Parameters
        ----------
        image_gcs_uri : str
            GCS URI of the artwork image (e.g. "gs://bucket/art.jpg").
            Pass "mock://test" to use the built-in mock for local testing.
        country : str
            ISO 3166-1 alpha-2 country code (MY, SG, TH, KH, VN, CN).
        sku : str
            Product SKU for BQ spec lookup (optional).
        product_type : str
            F&B product category for filtering checklist rules.
            Values: ALL, ISOTONIC, ENERGY_DRINK, DAIRY, ICE_CREAM, JUICE,
            RTD_TEA, WATER, CARBONATED_SOFT_DRINK, FLAVOURED_DRINK, SNACKS,
            CANNED_FOOD. Defaults to "ALL" (no filtering).
        reviewer_email : str
            Email of the artwork reviewer (for report metadata).
        has_annotation_layer : bool
            True when the artwork file contains pt/mm callout annotations
            (SRA design comp).  False for finished print-ready artwork.
        run_id : str
            Optional idempotency key.  Auto-generated if not provided.

        Returns
        -------
        dict
            JSON-serialisable compliance report (mirrors OrchestratorOutput
            Pydantic model).  Contains "overall_status", "checks", "csv_rows",
            "duration_seconds", "run_id".
        """
        if self._vision_processor is None:
            # Defensive: set_up() was not called (local testing path)
            self.set_up()

        # RE is FastAPI — can't use asyncio.run() directly.
        # Spin a new thread with its own event loop.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                self._run_in_new_loop,
                image_gcs_uri=image_gcs_uri,
                country=country,
                sku=sku,
                product_type=product_type,
                reviewer_email=reviewer_email,
                has_annotation_layer=has_annotation_layer,
                run_id=run_id,
            )
            return future.result(timeout=300)  # 5-min hard timeout

    # ------------------------------------------------------------------ #
    #  Internal async orchestration                                        #
    # ------------------------------------------------------------------ #

    def _run_in_new_loop(self, **kwargs: Any) -> dict[str, Any]:
        """Execute async orchestration in a fresh event loop (new thread)."""
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self._orchestrate(**kwargs))
        finally:
            loop.close()

    async def _orchestrate(
        self,
        image_gcs_uri: str,
        country: str,
        sku: str,
        product_type: str,
        reviewer_email: str,
        has_annotation_layer: bool,
        run_id: str,
    ) -> dict[str, Any]:
        """
        Core async orchestration pipeline:
          1. Vision pre-processing (VisionProcessor)
          2. Parallel BQ context prefetch (4 queries)
          3. Parallel agent execution (6 agents)
          4. Merge results -> ComplianceReport
        """
        import uuid

        from schemas.pydantic_models import Country, OrchestratorInput

        t0 = time.monotonic()
        run_id = run_id or str(uuid.uuid4())[:8]

        # ---- 1. Vision pre-processing --------------------------------- #
        try:
            country_enum = Country(country.upper())
        except ValueError:
            return self._error_response(
                run_id, f"Unsupported country code: {country!r}"
            )

        image_name = image_gcs_uri.split("/")[-1]
        is_mock = image_gcs_uri.startswith("mock://")

        if is_mock:
            from core.vision_prep import process_artwork_mock
            vision_output = process_artwork_mock(country=country_enum)
            vision_output = vision_output.model_copy(
                update={"product_sku": sku or vision_output.product_sku,
                        "product_type": product_type}
            )
        else:
            vision_output = self._vision_processor.process_artwork(
                image_path=image_gcs_uri,
                country=country_enum,
                run_id=run_id,
                product_sku=sku,
                has_annotation_layer=has_annotation_layer,
            )
            vision_output = vision_output.model_copy(
                update={"product_type": product_type}
            )

        # ---- 2. BQ context prefetch ----------------------------------- #
        loop = asyncio.get_running_loop()
        bq_context = await self._prefetch_bq_contexts(loop, country, sku, product_type)

        # ---- 3. Parallel agent execution ------------------------------ #
        agent_order = ["ocr", "website", "checklist", "specs", "competition", "insights"]
        tasks = [
            self._agents[name].run(vision_output, bq_context, image_name)
            for name in agent_order
        ]
        agent_results = await asyncio.gather(*tasks)

        # ---- 4. Build ComplianceReport -------------------------------- #
        from schemas.pydantic_models import (
            ComplianceReport,
            ComplianceReportRow,
            OrchestratorOutput,
        )

        all_rows: list[ComplianceReportRow] = []
        for result in agent_results:
            if result.run_status == "SYSTEM_ERROR":
                all_rows.append(
                    ComplianceReportRow.system_error_row(
                        agent_name=result.agent_name,
                        image_name=image_name,
                        country=country,
                        error_message=result.error_message or "Unknown error",
                    )
                )
            else:
                for check in result.checks:
                    all_rows.append(
                        ComplianceReportRow.from_single_check(
                            check=check,
                            agent_name=result.agent_name,
                            image_name=image_name,
                            country=country,
                        )
                    )

        report = ComplianceReport(
            run_id=run_id,
            image_name=image_name,
            image_gcs_path=image_gcs_uri,
            country=country,
            user_email=reviewer_email,
            rows=all_rows,
        )

        duration = round(time.monotonic() - t0, 2)

        # Serialise to plain dict for RE JSON transport
        return {
            "run_id": run_id,
            "overall_status": report.overall_status,
            "image_name": image_name,
            "country": country,
            "duration_seconds": duration,
            "total_checks": len(all_rows),
            "fail_count": sum(1 for r in all_rows if r.status == "FAIL"),
            "warn_count": sum(1 for r in all_rows if r.status == "WARN"),
            "pass_count": sum(1 for r in all_rows if r.status == "PASS"),
            "hitl_required": any(r.hitl_required for r in all_rows),
            "checks": [r.model_dump() for r in all_rows],
        }

    # ------------------------------------------------------------------ #
    #  BQ prefetch helpers                                                 #
    # ------------------------------------------------------------------ #

    async def _prefetch_bq_contexts(
        self,
        loop: asyncio.AbstractEventLoop,
        country: str,
        sku: str,
        product_type: str = "ALL",
    ) -> dict[str, Any]:
        """Run all 4 BQ queries in parallel; return merged context dict."""
        project = self.project_id

        queries = {
            "web_rules": f"""
                SELECT rule_id, actionable_rule, category, source_url, approved_by, approval_timestamp
                FROM `{project}.labelcheck_ai.Web_Rules`
                WHERE country = '{country}' AND is_active = TRUE
                ORDER BY category, approval_timestamp DESC
                LIMIT 60
            """,
            "_checklist_rows_raw": f"""
                SELECT rule_id, rule_logic, country, product_type, category, checklist_version
                FROM `{project}.labelcheck_ai.Checklist_Rules`
                WHERE country IN ('{country}', 'COMMON')
                  AND (product_type = '{product_type}'
                       OR product_type = 'ALL'
                       OR product_type IS NULL)
                  AND is_active = TRUE
                ORDER BY category, rule_id
                LIMIT 120
            """,
            "product_spec": f"""
                SELECT spec_id, product_sku, nip_json, mandatory_claims, source_document_gcs
                FROM `{project}.labelcheck_ai.Product_Specs`
                WHERE product_sku = '{sku}'
                  AND is_active = TRUE
                LIMIT 1
            """ if sku else None,
            "competition_db": f"""
                SELECT product_name, brand, country, claim_type, claim_text, source_gcs
                FROM `{project}.labelcheck_ai.Competition_DB`
                WHERE country = '{country}' AND is_active = TRUE
                ORDER BY inserted_at DESC LIMIT 40
            """,
        }

        async def _run_query(key: str, sql: str) -> tuple[str, Any]:
            if sql is None:
                return key, []
            rows = await loop.run_in_executor(
                None, self._query_bq_sync, sql
            )
            return key, rows

        results = await asyncio.gather(
            *[_run_query(k, q) for k, q in queries.items() if q is not None]
        )
        ctx: dict[str, Any] = {}
        for key, rows in results:
            ctx[key] = rows

        # Build formatted text versions for agent prompts
        # Keep raw row lists under their original keys; add formatted text keys
        from agents._base import BaseAgent
        ctx["checklist_rules"] = BaseAgent._rows_to_context(
            ctx.get("_checklist_rows_raw", [])
        )
        web_rows = ctx.get("web_rules", [])
        ctx["web_rules_rows"] = web_rows  # preserve raw rows
        ctx["web_rules"] = BaseAgent._rows_to_context(
            web_rows if isinstance(web_rows, list) else []
        )
        ctx["product_spec"] = BaseAgent._rows_to_context(
            ctx.get("product_spec", [])
        )
        ctx["competition_db"] = BaseAgent._rows_to_context(
            ctx.get("competition_db", [])
        )
        return ctx

    def _query_bq_sync(self, sql: str) -> list[dict]:
        """Run a BQ query synchronously; returns list of row dicts."""
        try:
            job = self._bq_client.query(sql)
            return [dict(row) for row in job.result()]
        except Exception:
            return []

    # ------------------------------------------------------------------ #
    #  Error helpers                                                       #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _error_response(run_id: str, message: str) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "overall_status": "SYSTEM_ERROR",
            "error": message,
            "checks": [],
        }


# ---------------------------------------------------------------------------
# Local smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-gcp-project")
    print(f"[smoke test] project={project}")

    app = LabelCheckReasoningEngine(project_id=project)
    app.set_up()

    result = app.query(
        image_gcs_uri="mock://test",
        country="MY",
        sku="test-product-240ml",
        product_type="ALL",
        reviewer_email="test@your-company.com",
    )

    print(f"[smoke test] overall_status : {result['overall_status']}")
    print(f"[smoke test] total_checks   : {result['total_checks']}")
    print(f"[smoke test] FAIL           : {result['fail_count']}")
    print(f"[smoke test] WARN           : {result['warn_count']}")
    print(f"[smoke test] PASS           : {result['pass_count']}")
    print(f"[smoke test] duration       : {result['duration_seconds']}s")
    print(f"[smoke test] hitl_required  : {result['hitl_required']}")

    # Pretty-print first 3 checks
    for row in result["checks"][:3]:
        print(
            f"  [{row['status']}] {row['agent_name']} | {row['mandate'][:60]}"
        )
