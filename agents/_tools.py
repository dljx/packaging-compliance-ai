"""
agents/_tools.py -- LangChain Tool Definitions for Vertex AI Reasoning Engine

Each of the 6 compliance agents is wrapped as a LangChain @tool so that:
  1. The RE orchestrator can invoke them by name.
  2. The tool descriptions surface in RE introspection / console UI.
  3. Future ADK-level tool routing can call agents individually.

Usage (from reasoning_engine_app.py or ADK orchestrator)
----------------------------------------------------------
  from agents._tools import build_agent_tools

  tools = build_agent_tools(project_id="your-gcp-project")
  # tools["run_ocr_check"](vision_output, bq_context, image_name)

Note: These tools wrap the agents' async .run() coroutine via
asyncio.get_event_loop().run_until_complete() — they are designed for
use inside an already-running async context (RE / FastAPI). If calling
from a sync context, use the ThreadPoolExecutor pattern in
reasoning_engine_app.py instead.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from schemas.pydantic_models import AgentResult, VisionPreProcessingOutput


def build_agent_tools(project_id: str) -> dict[str, Any]:
    """
    Instantiate all 6 agents and return a dict of LangChain tool callables.

    Keys match the function names decorated with @tool.

    Parameters
    ----------
    project_id : str
        GCP project ID passed to each agent for Vertex AI / BQ access.

    Returns
    -------
    dict[str, callable]
        Map of tool_name -> bound async coroutine.
    """
    from agents.agent_1_ocr import Agent1OCR
    from agents.agent_2_website import Agent2Website
    from agents.agent_3_checklist import Agent3Checklist
    from agents.agent_4_specs import Agent4Specs
    from agents.agent_5_competition import Agent5Competition
    from agents.agent_6_insights import Agent6Insights

    ocr         = Agent1OCR(project_id)
    website     = Agent2Website(project_id)
    checklist   = Agent3Checklist(project_id)
    specs       = Agent4Specs(project_id)
    competition = Agent5Competition(project_id)
    insights    = Agent6Insights(project_id)

    # ------------------------------------------------------------------ #
    #  Tool definitions                                                    #
    # ------------------------------------------------------------------ #

    @tool
    async def run_ocr_check(
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> AgentResult:
        """
        Agent 1 – OCR & Font-Size Compliance Check.

        Analyses the artwork label using multimodal vision + OCR text.
        Checks font sizes against country-specific minimums (e.g. MY: 4pt,
        SG: 1.5pt).  Produces deterministic PASS/FAIL for every text element
        that has a declared size in the annotation layer.

        Args:
            vision_output: Canonical pre-processed artwork from VisionProcessor.
            bq_context: Pre-fetched BQ context dict (not used by Agent 1).
            image_name: Artwork filename for report metadata.

        Returns:
            AgentResult with list[SingleCheck] covering OCR and font-size findings.
        """
        return await ocr.run(vision_output, bq_context, image_name)

    @tool
    async def run_website_rules_check(
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> AgentResult:
        """
        Agent 2 – Regulatory Web Rules Compliance Check.

        Compares the artwork against the latest actionable rules scraped
        from official government websites (HPB Singapore, FSQP Malaysia,
        Thai FDA, etc.) stored in the Web_Rules BQ table.

        Args:
            vision_output: Canonical pre-processed artwork from VisionProcessor.
            bq_context: Pre-fetched BQ context; must contain 'web_rules' key.
            image_name: Artwork filename for report metadata.

        Returns:
            AgentResult with one SingleCheck per regulatory rule.
        """
        return await website.run(vision_output, bq_context, image_name)

    @tool
    async def run_checklist_audit(
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> AgentResult:
        """
        Agent 3 – Master SRA Checklist Audit (CHK-01 + product checklists).

        Audits every item in the Checklist_Rules BQ table.  Font-size
        items use deterministic pre-computed verdicts; all other items are
        evaluated by the LLM against OCR text.

        Args:
            vision_output: Canonical pre-processed artwork from VisionProcessor.
            bq_context: Pre-fetched BQ context; must contain 'checklist_rules'
                        and '_checklist_rows_raw' keys.
            image_name: Artwork filename for report metadata.

        Returns:
            AgentResult with one SingleCheck per checklist item.
        """
        return await checklist.run(vision_output, bq_context, image_name)

    @tool
    async def run_specs_check(
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> AgentResult:
        """
        Agent 4 – Product Specifications Cross-Reference.

        Cross-references Nutrition Information Panel (NIP) values on the
        label against approved product specifications in the Product_Specs
        BQ table.  Applies +/-1 unit tolerance for numeric values.

        Args:
            vision_output: Canonical pre-processed artwork from VisionProcessor.
            bq_context: Pre-fetched BQ context; must contain 'product_spec' key.
            image_name: Artwork filename for report metadata.

        Returns:
            AgentResult with one SingleCheck per spec nutrient/claim.
        """
        return await specs.run(vision_output, bq_context, image_name)

    @tool
    async def run_competition_analysis(
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> AgentResult:
        """
        Agent 5 – Competitive Intelligence Analysis (advisory).

        Benchmarks the artwork claims against competitor claims in the
        Competitor_Claims BQ table.  Produces WARN/PASS only (never FAIL)
        as findings are strategic, not regulatory.

        Args:
            vision_output: Canonical pre-processed artwork from VisionProcessor.
            bq_context: Pre-fetched BQ context; must contain 'competition_db' key.
            image_name: Artwork filename for report metadata.

        Returns:
            AgentResult with advisory SingleChecks (no FAIL status).
        """
        return await competition.run(vision_output, bq_context, image_name)

    @tool
    async def run_insights_generation(
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> AgentResult:
        """
        Agent 6 – Regulatory Intelligence & Insights.

        Generates 5-7 high-value insights per artwork: visual hierarchy,
        allergen best practices, claim substantiation gaps, printing risks,
        and upcoming regulatory watch items.  No BQ dependency — always runs.

        Args:
            vision_output: Canonical pre-processed artwork from VisionProcessor.
            bq_context: Not required; Agent 6 uses country-specific internal context.
            image_name: Artwork filename for report metadata.

        Returns:
            AgentResult with actionable insight SingleChecks.
        """
        return await insights.run(vision_output, bq_context, image_name)

    # ------------------------------------------------------------------ #
    #  Return as named dict for easy lookup                                #
    # ------------------------------------------------------------------ #
    return {
        "run_ocr_check":            run_ocr_check,
        "run_website_rules_check":  run_website_rules_check,
        "run_checklist_audit":      run_checklist_audit,
        "run_specs_check":          run_specs_check,
        "run_competition_analysis": run_competition_analysis,
        "run_insights_generation":  run_insights_generation,
    }


def get_tool_list(project_id: str) -> list[Any]:
    """
    Return all 6 agent tools as a flat list.

    Convenience wrapper for passing to vertexai.preview.reasoning_engines
    or LangChain agent executors.

    Parameters
    ----------
    project_id : str
        GCP project ID.

    Returns
    -------
    list of LangChain tool callables.
    """
    return list(build_agent_tools(project_id).values())
