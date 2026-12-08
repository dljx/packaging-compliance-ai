"""
agents/agent_4_specs.py -- The Product Facts Agent

Cross-references the NIP table and ingredient list on the artwork against the
official product specification stored in BigQuery (compiled from SPEC-02 / MEMO
documents by specs_compiler.py).

Two verification domains
------------------------
1. NIP (Nutrition Information Panel): every numeric value on the label must match
   the BQ spec exactly.  Tolerance for rounding: ±1 unit (e.g., "69 kcal" == "70 kcal"
   after rounding, but "69" != "89").

2. Ingredient list: the full ingredient declaration on the label (English and
   local language where applicable) must match the spec.  Order (descending by
   weight) and additive E-numbers are verified.

BQ query (pre-fetched by orchestrator)
----------------------------------------
SELECT product_name, product_sku, formulation_code, net_volume, country_of_use,
       ingredient_list, nip_json, mandatory_claims, storage_instructions,
       country_of_origin
FROM `{project}.labelcheck_ai.Product_Specs`
WHERE product_sku = '{sku}'
  AND is_active = TRUE
LIMIT 1

Fallback when product_sku is None or BQ is empty
-------------------------------------------------
Agent attempts a best-effort NIP/ingredient review from OCR text only.
No numeric cross-reference is possible; all checks are WARN.
"""

from __future__ import annotations

import json
from typing import Any

from agents._base import BaseAgent
from schemas.pydantic_models import AgentName, ComplianceStatus, SingleCheck, VisionPreProcessingOutput


class Agent4Specs(BaseAgent):
    """Product Facts Agent -- NIP cross-reference + ingredient verification."""

    AGENT_NAME = AgentName.SPECS

    def _build_prompt(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
    ) -> tuple[str, str]:
        country = vision_output.country.value
        spec_text = bq_context.get("product_spec", "(No product spec found in BigQuery.)")

        system_prompt = f"""You are a product specification verification expert at FoodCo Ltd.
Your task is to cross-reference the Nutrition Information Panel (NIP) and ingredient
list on the packaging artwork against the official product specification.

Verification rules:
1. NIP values: compare every number on the label against the BQ spec.
   - PASS: values match (allow ±1 unit rounding tolerance).
   - FAIL: clear mismatch (e.g., label says 89 kcal, spec says 69 kcal).
   - WARN: value present on label but not in spec, or vice versa.
2. Ingredient list:
   - FAIL: ingredients present on label not in spec, or vice versa.
   - FAIL: ingredients in wrong order (descending by weight rule).
   - WARN: additive E-numbers differ in naming convention but refer to same substance.
3. Mandatory claims: verify all spec-mandated claims appear on the label.
4. Storage instructions: verify the label matches the spec.
5. Country of origin: verify declared origin matches spec.

If the product spec is not available, produce WARN checks based on OCR text
review only and note that spec cross-reference was not possible.

Be precise: quote the exact spec value and the exact label value in observations."""

        user_prompt = f"""## Artwork Label Text
{vision_output.full_text or "(empty)"}

## Country
{country}

## Product Spec from BigQuery
{spec_text}

## Task
Verify the label against the product specification above.
Produce one SingleCheck per verification domain:
1. NIP values accuracy (one check per nutrient row)
2. Ingredient list completeness and order
3. Mandatory claims presence
4. Storage instructions
5. Country of origin declaration

If no spec is available, produce one WARN check per domain explaining what manual
verification is required."""

        return system_prompt, user_prompt

    async def _run_agent(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> list[SingleCheck]:
        spec_text = bq_context.get("product_spec", "")
        if not spec_text or spec_text.strip() == "(No records found.)":
            # Best-effort from OCR alone
            return [self._no_data_check(
                f"Product Spec (SKU: {vision_output.product_sku or 'unknown'})",
                vision_output.country.value,
            )]

        system_prompt, user_prompt = self._build_prompt(vision_output, bq_context)
        result = await self._invoke_structured(system_prompt, user_prompt)
        return result.checks
