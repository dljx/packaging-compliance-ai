"""
agents/agent_2_website.py -- The Regulatory Agent

Queries Web_Rules in BigQuery for the target country and compares
the artwork against the latest actionable rules scraped from government sites
(HPB Singapore, FSQP Malaysia, Thai FDA, etc.).

Category-Grouped Batching
--------------------------
Web rules are grouped by their RuleCategory before any LLM calls.
Each category produces one focused prompt, keeping the LLM's attention
on a single type of compliance requirement at a time (e.g., only LOGOS
rules are in the LOGOS batch, only WARNINGS rules are in the WARNINGS batch).

This prevents the "lost in the middle" effect and avoids context overload
when a country has 60+ rules across diverse compliance areas.

Processing order (same priority as Agent 3):
  WARNINGS → LEGAL_LINES → LOGOS → INGREDIENTS_NIP → TYPOGRAPHY →
  STORAGE_USAGE → REGIONAL_TRANSLATIONS → CLAIMS_MARKETING → UNCATEGORISED

Fallback for uncategorised rules (legacy BQ data pre-migration):
  Rules with no category field are grouped under UNCATEGORISED and processed
  as a single batch at the end.

BQ query (pre-fetched by orchestrator)
----------------------------------------
SELECT rule_id, actionable_rule, category, source_url, approved_by, approval_timestamp
FROM `{project}.labelcheck_ai.Web_Rules`
WHERE country = '{country}'
  AND is_active = TRUE
ORDER BY category, approval_timestamp DESC
LIMIT 60

Behaviour when BQ is empty
---------------------------
Returns a single WARN check noting that no web rules are loaded yet.
This is expected pre-compiler and does not block the report.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from agents._base import BaseAgent
from schemas.pydantic_models import (
    AgentName,
    ComplianceStatus,
    RuleCategory,
    SingleCheck,
    VisionPreProcessingOutput,
)

logger = logging.getLogger(__name__)

_COUNTRY_LONG = {
    "SG": "Singapore (HPB / SFA)",
    "MY": "Malaysia (FSQP / MOH)",
    "TH": "Thailand (Thai FDA / ACFS)",
    "KH": "Cambodia (CAMCONTROL)",
    "VN": "Vietnam (MARD / MOH)",
    "CN": "China (GB standards / CFDA)",
}

_REGULATORY_URLS = {
    "SG": "https://www.hpb.gov.sg  |  https://www.sfa.gov.sg",
    "MY": "https://www.fsq.moh.gov.my",
    "TH": "https://food.fda.moph.go.th",
    "KH": "https://www.camcontrol.gov.kh",
    "VN": "https://vfa.gov.vn",
    "CN": "https://www.nhc.gov.cn",
}

# Processing priority (most safety-critical first — mirrors Agent 3)
_CATEGORY_PRIORITY: list[str] = [
    RuleCategory.WARNINGS.value,
    RuleCategory.LEGAL_LINES.value,
    RuleCategory.LOGOS.value,
    RuleCategory.INGREDIENTS_NIP.value,
    RuleCategory.TYPOGRAPHY.value,
    RuleCategory.STORAGE_USAGE.value,
    RuleCategory.REGIONAL_TRANSLATIONS.value,
    RuleCategory.CLAIMS_MARKETING.value,
    "UNCATEGORISED",
]

# Per-category guidance injected into the system prompt
_CATEGORY_GUIDANCE: dict[str, str] = {
    RuleCategory.TYPOGRAPHY.value:
        "Your focus: font sizes, formatting mandates, minimum size requirements.",
    RuleCategory.WARNINGS.value:
        "Your focus: mandatory warning statements and prohibited claim language. "
        "Verbatim accuracy is critical.",
    RuleCategory.LOGOS.value:
        "Your focus: required regulatory logos and certification marks. "
        "Report WARN if presence cannot be confirmed from OCR text alone.",
    RuleCategory.INGREDIENTS_NIP.value:
        "Your focus: NIP table completeness, ingredient list order, allergen declarations.",
    RuleCategory.LEGAL_LINES.value:
        "Your focus: country of origin, manufacturer/importer details, lot code, BBD format.",
    RuleCategory.STORAGE_USAGE.value:
        "Your focus: storage conditions, handling instructions, serving directions.",
    RuleCategory.REGIONAL_TRANSLATIONS.value:
        "Your focus: bilingual and local-language requirements on the label.",
    RuleCategory.CLAIMS_MARKETING.value:
        "Your focus: health claims, nutrition claims, and marketing language compliance.",
    "UNCATEGORISED":
        "Evaluate each rule against the label text.",
}


class Agent2Website(BaseAgent):
    """Regulatory Agent -- category-grouped batching against Web_Rules."""

    AGENT_NAME = AgentName.WEBSITE

    def _build_prompt(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
    ) -> tuple[str, str]:
        """Retained for base-class interface compliance; not used in _run_agent."""
        country = vision_output.country.value
        country_long = _COUNTRY_LONG.get(country, country)
        rules_text = bq_context.get("web_rules", "(No rules loaded.)")
        system_prompt = self._build_category_system_prompt("UNCATEGORISED", country_long)
        user_prompt = (
            f"## Artwork Label Text\n{vision_output.full_text or '(empty)'}\n\n"
            f"## Active Web Rules\n{rules_text}"
        )
        return system_prompt, user_prompt

    @staticmethod
    def _build_category_system_prompt(category: str, country_long: str) -> str:
        guidance = _CATEGORY_GUIDANCE.get(category, _CATEGORY_GUIDANCE["UNCATEGORISED"])
        return (
            f"You are a senior food labelling regulatory compliance officer "
            f"specialising in {country_long} labelling law.\n\n"
            f"This batch covers the {category} category. {guidance}\n\n"
            "General rules for this audit batch:\n"
            "  • Evaluate EVERY rule listed below — do not skip any.\n"
            "  • Think step by step: (1) locate the relevant label element, "
            "(2) compare against the rule, (3) state your verdict.\n"
            "  • PASS when clearly compliant, FAIL when clearly non-compliant, "
            "WARN when you cannot determine from OCR text alone.\n"
            "  • Be specific: cite the exact clause and the exact label text.\n"
            "  • confidence_score: 95+ only when you can directly quote compliance or violation.\n"
            "  • citation_links: always include the regulatory URL for FAIL and WARN findings."
        )

    async def _run_agent(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> list[SingleCheck]:
        country = vision_output.country.value
        country_long = _COUNTRY_LONG.get(country, country)
        reg_urls = _REGULATORY_URLS.get(country, "N/A")

        # ── Try to get raw rule rows (populated by orchestrator in prefetch) ─
        web_rule_rows: list[dict] = bq_context.get("web_rules_rows", [])

        # ── Fallback: parse formatted text if rows not available ────────────
        if not web_rule_rows:
            rules_raw = bq_context.get("web_rules", "")
            if not rules_raw or rules_raw.strip() == "(No records found.)":
                return [self._no_data_check("Active Web Rules", country)]
            # Legacy path: treat each non-empty line as an uncategorised rule
            rule_lines = [l.strip() for l in rules_raw.splitlines() if l.strip()]
            logger.warning(
                "[Agent2] No raw web rule rows — falling back to text batching "
                "(%d lines) for %s.", len(rule_lines), image_name,
            )
            return await self._run_text_batched_checks(
                rule_lines, country_long, reg_urls, vision_output, image_name
            )

        # ── No-data check ────────────────────────────────────────────────────
        if not web_rule_rows:
            return [self._no_data_check("Active Web Rules", country)]

        # ── Group by category ────────────────────────────────────────────────
        category_groups: dict[str, list[dict]] = defaultdict(list)
        for row in web_rule_rows:
            cat = (row.get("category") or "UNCATEGORISED").upper()
            if cat not in _CATEGORY_PRIORITY:
                cat = "UNCATEGORISED"
            category_groups[cat].append(row)

        total_rules = sum(len(v) for v in category_groups.values())
        logger.info(
            "[Agent2] %s — %d rules across %d categories: %s",
            image_name,
            total_rules,
            len(category_groups),
            {k: len(v) for k, v in category_groups.items()},
        )

        # ── Process each category batch (priority order) ─────────────────────
        all_checks: list[SingleCheck] = []

        sorted_cats = sorted(
            category_groups.keys(),
            key=lambda c: _CATEGORY_PRIORITY.index(c) if c in _CATEGORY_PRIORITY
                          else len(_CATEGORY_PRIORITY),
        )

        for category in sorted_cats:
            rules = category_groups[category]
            logger.info(
                "[Agent2] Processing %s batch (%d rules) for %s",
                category, len(rules), image_name,
            )

            system_prompt = self._build_category_system_prompt(category, country_long)
            rules_text = "\n".join(
                f"{i}. {r.get('actionable_rule', str(r))}"
                for i, r in enumerate(rules, 1)
            )
            # Collect source URLs for citation
            source_urls = list({
                r.get("source_url") for r in rules if r.get("source_url")
            })
            urls_text = "\n".join(f"  - {u}" for u in source_urls) or reg_urls

            user_prompt = (
                f"## Artwork Label Text\n{vision_output.full_text or '(empty)'}\n\n"
                f"## Country\n{country_long}\n\n"
                f"## Regulatory Source URLs\n{urls_text}\n\n"
                f"## {category} Rules — Evaluate ALL {len(rules)} rule(s) below\n"
                f"{rules_text}\n\n"
                "## Task\n"
                f"Evaluate each of the {len(rules)} {category} rule(s) above.\n"
                "Think step by step:\n"
                "  Step 1 — Locate the relevant label element.\n"
                "  Step 2 — Compare against the rule.\n"
                "  Step 3 — State PASS / FAIL / WARN.\n\n"
                "Produce one SingleCheck per rule.\n"
                "  mandate     = the rule text (quote it exactly)\n"
                "  observations = what you found on the label\n"
                "  citation_links = the source URL for this rule"
            )

            try:
                result = await self._invoke_structured(system_prompt, user_prompt)
                logger.info(
                    "[Agent2] %s batch produced %d check(s).",
                    category, len(result.checks),
                )
                all_checks.extend(result.checks)
            except Exception as exc:
                logger.error(
                    "[Agent2] %s batch FAILED for %s: %s",
                    category, image_name, exc,
                )
                all_checks.append(SingleCheck(
                    mandate=f"[{category}] Batch processing error",
                    observations=f"This category batch failed: {str(exc)[:200]}",
                    status=ComplianceStatus.WARN,
                    confidence_score=0.0,
                    reasoning="Agent batch error — retry or review logs.",
                    hitl_required=True,
                ))

        logger.info(
            "[Agent2] %s — completed: %d total check(s) across %d batches.",
            image_name, len(all_checks), len(sorted_cats),
        )
        return all_checks

    async def _run_text_batched_checks(
        self,
        rule_lines: list[str],
        country_long: str,
        reg_urls: str,
        vision_output: VisionPreProcessingOutput,
        image_name: str,
    ) -> list[SingleCheck]:
        """
        Legacy fallback: text-line batching when raw rule rows are not available.
        Used for data pre-dating the category migration.
        Groups rule lines into RULE_BATCH_SIZE chunks and runs parallel calls.
        """
        system_prompt = self._build_category_system_prompt("UNCATEGORISED", country_long)
        user_prompt_template = (
            f"## Artwork Label Text\n{vision_output.full_text or '(empty)'}\n\n"
            f"## Country\n{country_long}\n\n"
            f"## Regulatory Source URLs\n{reg_urls}\n\n"
            "## Rules Batch\n{batch_rules}\n\n"
            "## Task\nFor each rule, produce one SingleCheck.\n"
            "mandate = the rule text; observations = what you found on the label."
        )
        return await self._run_batched_checks(
            rule_lines=rule_lines,
            system_prompt=system_prompt,
            user_prompt_template=user_prompt_template,
        )
