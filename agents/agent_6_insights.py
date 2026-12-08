"""
agents/agent_6_insights.py -- The Design & Compliance Insights Agent

Uses Gemini's foundational knowledge (no BQ context needed) to provide
general industry design and compliance observations that fall outside the
scope of the other 5 agents.

Focus areas
-----------
1. Visual hierarchy and readability: are mandatory elements (NIP, ingredients,
   allergens) visually distinguishable from marketing copy?
2. Allergen call-outs: are allergens clearly highlighted per best practice?
3. Claim substantiation flags: are any claims (e.g. "low fat", "high fibre")
   likely to require specific nutrient thresholds under any of the 6 target
   market regulations?
4. Label architecture best practice: is the information density appropriate?
   Are there known printing-registration risks (e.g. fine text over busy backgrounds)?
5. Emerging regulation watch: are there any upcoming regulatory changes in the
   target market that FMCG Client should be aware of for this product category?

Output posture: advisory (WARN/PASS).  This agent never produces FAIL.
It is the "senior consultant looking over the shoulder" perspective.
"""

from __future__ import annotations

from typing import Any

from agents._base import BaseAgent
from schemas.pydantic_models import AgentName, SingleCheck, VisionPreProcessingOutput

_COUNTRY_CONTEXT = {
    "SG": "Singapore -- HPB Healthier Choice Symbol scheme; SFA food regulations; "
          "strong allergen labelling enforcement.",
    "MY": "Malaysia -- Food Act 1983 + Food Regulations 1985; JAKIM Halal requirements; "
          "upcoming MyFatigue salt/sugar reduction targets.",
    "TH": "Thailand -- Thai FDA Food Act; GDA labelling mandatory; "
          "Brand/Product Brand subscript requirements unique to Thailand.",
    "KH": "Cambodia -- CAMCONTROL food safety framework; relatively nascent labelling law; "
          "Khmer language requirements.",
    "VN": "Vietnam -- Decree 43/2017 on goods labelling; MARD/MOH dual oversight; "
          "Vietnamese language mandatory.",
    "CN": "China -- GB 7718-2011 general standard; GB 28050-2011 nutrition labelling; "
          "mandatory Chinese characters.",
}


class Agent6Insights(BaseAgent):
    """Design & Compliance Insights Agent -- foundational knowledge advisory."""

    AGENT_NAME = AgentName.INSIGHTS

    def _build_prompt(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
    ) -> tuple[str, str]:
        country = vision_output.country.value
        market_context = _COUNTRY_CONTEXT.get(country, f"Market: {country}")

        system_prompt = f"""You are a senior food packaging design and regulatory compliance
consultant with 20 years of experience across Southeast Asia and China.

You are reviewing an FMCG Client product label for general design quality and compliance
best practices.  You draw on your foundational knowledge of food labelling
regulations, consumer protection law, and industry design standards.

Your output posture:
- All checks are PASS or WARN -- you identify risks and opportunities, not violations.
- Be specific and actionable: if you flag a risk, explain exactly what to check or change.
- confidence_score: your certainty that your observation is relevant (0-100).
- citation_links: include regulatory URLs where your observation references a specific law.
- Produce 5-7 high-value insights, not an exhaustive list."""

        user_prompt = f"""## Artwork Label Text
{vision_output.full_text or "(empty)"}

## Market Context
{market_context}

## OCR Quality Metrics
- Mean confidence: {vision_output.ocr_extraction_confidence:.2%}
- Total text blocks (deduplicated): {len(vision_output.deduplicated_text_blocks)}
- Mapped font-size requirements: {len(vision_output.mapped_requirements)}

## Task
Provide 5-7 high-value compliance and design insights for this label.

Cover at minimum:
1. Visual hierarchy and readability of mandatory elements.
2. Allergen declaration best practice.
3. Any claims on the label that may require nutrient threshold substantiation.
4. Label architecture and printing risk observations.
5. One upcoming regulatory watch item for {country} relevant to this product category.

Format:
  mandate     = the design principle or regulatory watch area
  observations = your specific observation about this label
  status      = PASS (good practice) or WARN (risk to address)"""

        return system_prompt, user_prompt

    async def _run_agent(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> list[SingleCheck]:
        # Agent 6 always runs -- no BQ dependency
        system_prompt, user_prompt = self._build_prompt(vision_output, bq_context)
        result = await self._invoke_structured(system_prompt, user_prompt)
        return result.checks
