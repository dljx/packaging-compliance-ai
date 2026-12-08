"""
agents/agent_5_competition.py -- The Competitive Intelligence Agent

Compares the artwork's product claims, positioning language, and design elements
against competitor products stored in Competition_DB.

Output posture: advisory (WARN/PASS), never FAIL.
Rationale: competitive differentiation is strategic, not regulatory.
A claim being similar to a competitor's is a business risk, not a compliance violation.

BQ query (pre-fetched by orchestrator)
----------------------------------------
SELECT product_name, brand, claim, claim_type, country, source, verified_date
FROM `{project}.labelcheck_ai.Competition_DB`
WHERE country = '{country}'
ORDER BY verified_date DESC
LIMIT 30
"""

from __future__ import annotations

from typing import Any

from agents._base import BaseAgent
from schemas.pydantic_models import AgentName, SingleCheck, VisionPreProcessingOutput


class Agent5Competition(BaseAgent):
    """Competitive Intelligence Agent -- claim differentiation vs. Competition_DB."""

    AGENT_NAME = AgentName.COMPETITION

    def _build_prompt(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
    ) -> tuple[str, str]:
        country = vision_output.country.value
        comp_text = bq_context.get("competition_db", "(No competitor data loaded.)")

        system_prompt = f"""You are a competitive intelligence analyst for FMCG Client food and beverage packaging.

Your task: compare the FMCG Client product's on-pack claims, descriptors, and positioning
language against competitor products in the {country} market.

Analysis framework:
1. Unique claims: identify claims on this label that no competitor has.
2. Parity claims: identify claims shared with competitors (potential differentiation risk).
3. Missing claims: identify claims common in the category that this product lacks.
4. Claim accuracy risk: flag any claim that looks like it could invite regulatory
   scrutiny or consumer complaints (e.g., absolute superlatives like "the best").

Output posture: all checks are PASS or WARN -- never FAIL.
Competitive observations are advisory, not compliance violations.
confidence_score: based on how clear the competitive overlap/gap is.
citation_links: include source URLs from the competitor data where available."""

        user_prompt = f"""## FMCG Client Artwork Label Text
{vision_output.full_text or "(empty)"}

## Country
{country}

## Competitor Data from BigQuery
{comp_text}

## Task
Analyse the FMCG Client label claims against the competitor data above.
Produce 3-5 SingleCheck items covering:
1. Unique claim strengths (PASS)
2. Parity claims and differentiation risks (WARN)
3. Missing category-standard claims (WARN)
4. Any claim that may attract regulatory scrutiny (WARN)

If no competitor data is available, produce a WARN check and suggest
running competition_db_compiler to populate the database."""

        return system_prompt, user_prompt

    async def _run_agent(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> list[SingleCheck]:
        comp_text = bq_context.get("competition_db", "")
        if not comp_text or comp_text.strip() == "(No records found.)":
            return [self._no_data_check("Competition DB", vision_output.country.value)]

        system_prompt, user_prompt = self._build_prompt(vision_output, bq_context)
        result = await self._invoke_structured(system_prompt, user_prompt)
        return result.checks
