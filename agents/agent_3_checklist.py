"""
agents/agent_3_checklist.py -- The Master Checklist Agent

Audits the artwork against Checklist_Rules (CHK-01 multi-country PDF
and product-specific checklists in CSV format).

Key feature: Category-Grouped Targeted Batching
-------------------------------------------------
Instead of passing all rules in a single prompt (which causes "prompt noise"
and degrades LLM focus), this agent groups rules by their RuleCategory and
sends one focused LLM call per category group.

Processing order (priority-first):
  1. WARNINGS            — mandatory warnings / prohibited phrases
  2. LEGAL_LINES         — origin, manufacturer, lot code, BBD
  3. LOGOS               — regulatory logos / certifications
  4. INGREDIENTS_NIP     — NIP table, ingredient list, allergens
  5. TYPOGRAPHY          — font sizes (uses pre-computed verdicts as ground truth)
  6. STORAGE_USAGE       — storage / handling instructions
  7. REGIONAL_TRANSLATIONS — bilingual / local-language requirements
  8. CLAIMS_MARKETING    — health claims / marketing copy
  9. UNCATEGORISED       — legacy rules without a category assigned

Priority ordering ensures that if a batch fails, the most safety-critical
checks (warnings, legal lines) are already committed to the result list.

Font-size pre-computation
--------------------------
Before any LLM calls, _precompute_checklist_font_checks() runs deterministic
PASS/FAIL verdicts from mapped_requirements. These are injected into the
TYPOGRAPHY batch prompt as ground truth. After all batches, any font verdict
not covered by the LLM is appended directly to avoid gaps.

REGIONAL_TRANSLATIONS special handling
----------------------------------------
When processing the REGIONAL_TRANSLATIONS batch, the product spec's ingredient
list and mandatory claims (from Product_Specs BQ) are included in the prompt
so the LLM can verify that local-language text accurately matches the English spec.

BQ query (pre-fetched by orchestrator)
----------------------------------------
SELECT rule_id, rule_logic, country, product_type, category, checklist_version
FROM `{project}.labelcheck_ai.Checklist_Rules`
WHERE country IN ('{country}', 'COMMON')
  AND (product_type = '{product_type}' OR product_type = 'ALL' OR product_type IS NULL)
  AND is_active = TRUE
ORDER BY category, rule_id
LIMIT 120
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any, Optional

from agents._base import BaseAgent
from schemas.pydantic_models import (
    AgentName,
    ComplianceStatus,
    MappedRequirement,
    RuleCategory,
    SingleCheck,
    VisionPreProcessingOutput,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex helpers for deterministic font-size pre-computation
# ---------------------------------------------------------------------------

_PT_FROM_DESC_RE = re.compile(r"(?i)min(?:imum)?\.?\s*(\d+(?:\.\d+)?)\s*(?:pt|point|points?)")
_MM_FROM_DESC_RE = re.compile(r"(?i)min(?:imum)?\.?\s*(\d+(?:\.\d+)?)\s*mm")
_PT_FROM_REQ_RE = re.compile(r"(\d+(?:\.\d+)?)\s*pt", re.I)
_MM_FROM_REQ_RE = re.compile(r"(\d+(?:\.\d+)?)\s*mm", re.I)

# ---------------------------------------------------------------------------
# Category processing order (most safety-critical first)
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Per-category system prompt guidance (injected into every batch call)
# ---------------------------------------------------------------------------

_CATEGORY_GUIDANCE: dict[str, str] = {
    RuleCategory.TYPOGRAPHY.value: (
        "You are a typography compliance specialist. Your ONLY focus in this batch is "
        "font sizes, text weights, minimum size requirements, and formatting mandates "
        "(BOLD, CAPS, ITALIC, etc.).\n"
        "Use the pre-computed font-size verdicts as ground truth — do NOT contradict them. "
        "For each rule, confirm the verdict or add a contextual observation."
    ),
    RuleCategory.WARNINGS.value: (
        "You are a mandatory warnings compliance specialist. Your ONLY focus in this batch "
        "is mandatory warning statements, advisory notices, and prohibited claim language.\n"
        "Verbatim accuracy is critical: a warning FAILS if even a single word differs from "
        "the mandated text. Quote both the required text and what appears on the label."
    ),
    RuleCategory.LOGOS.value: (
        "You are a regulatory logo compliance specialist. Your ONLY focus in this batch "
        "is required logos, certification marks, and regulatory symbols (e.g. Halal, "
        "Nutri-Grade, Healthier Choice Symbol, recyclability marks).\n"
        "Logos are not always captured in OCR text — report WARN if presence cannot be "
        "confirmed from text alone, and explain what visual check is required."
    ),
    RuleCategory.INGREDIENTS_NIP.value: (
        "You are a nutrition and ingredients compliance specialist. Your ONLY focus in "
        "this batch is: NIP table format and completeness, ingredient list order "
        "(descending by weight), E-number declarations, and allergen statements.\n"
        "Flag any nutrient that is declared on the label but absent from the rules, "
        "and any nutrient required by the rules but missing from the label."
    ),
    RuleCategory.LEGAL_LINES.value: (
        "You are a legal lines compliance specialist. Your ONLY focus in this batch is "
        "mandatory legal text: country of origin, manufacturer name and address, importer "
        "or distributor details, lot/batch code format, and best-before date format.\n"
        "These are binary checks: either the required text is present and correct (PASS) "
        "or it is absent/incorrect (FAIL). Report the exact text found and the requirement."
    ),
    RuleCategory.STORAGE_USAGE.value: (
        "You are a storage and usage instructions compliance specialist. Your ONLY focus "
        "in this batch is storage conditions, handling instructions, serving directions, "
        "and safe usage statements.\n"
        "Temperature and handling requirements must be exact — a deviation in temperature "
        "value (e.g., -18°C vs -15°C) is a FAIL."
    ),
    RuleCategory.REGIONAL_TRANSLATIONS.value: (
        "You are a multilingual label compliance specialist. Your ONLY focus in this batch "
        "is bilingual and multilingual requirements: that mandatory elements appear in the "
        "required local language alongside English, and that translations are accurate.\n"
        "If the product spec ingredient list is provided, use it to verify that local-"
        "language ingredient text matches the approved English spec. A translation that "
        "omits an ingredient or adds one not in the spec is a FAIL."
    ),
    RuleCategory.CLAIMS_MARKETING.value: (
        "You are a claims and marketing compliance specialist. Your ONLY focus in this "
        "batch is health claims, nutrition claims, product descriptors, and marketing "
        "language on the label.\n"
        "Check that each claim is substantiated by the NIP values on the label. Flag "
        "any claim that uses prohibited absolute superlatives or that may require "
        "regulatory pre-approval. These are WARN findings — not FAIL — unless the "
        "rule explicitly prohibits the claim."
    ),
    "UNCATEGORISED": (
        "You are a packaging compliance auditor. Evaluate each rule in this batch against "
        "the label text. Produce PASS / FAIL / WARN per rule with specific observations."
    ),
}


# ---------------------------------------------------------------------------
# Deterministic font-size pre-computation (unchanged from previous version)
# ---------------------------------------------------------------------------

def _precompute_checklist_font_checks(
    checklist_rows: list[dict],
    mapped_reqs: list[MappedRequirement],
) -> list[dict]:
    """
    Deterministically compute font-size pass/fail verdicts by matching
    checklist minimum-size rules against the mapped_requirements geometry.

    Returns a list of verdict dicts embedded in the TYPOGRAPHY batch prompt
    as ground truth — the LLM confirms context but cannot override the numeric
    comparison result.
    """
    verdicts = []

    for rule in checklist_rows:
        desc = str(rule.get("rule_logic", rule.get("description", "")))
        item = rule.get("rule_id", rule.get("item_number", "?"))

        min_pt: Optional[float] = None
        m = _PT_FROM_DESC_RE.search(desc)
        if m:
            min_pt = float(m.group(1))
        else:
            m2 = _MM_FROM_DESC_RE.search(desc)
            if m2:
                min_pt = round(float(m2.group(1)) * 2.835, 1)

        if min_pt is None:
            continue

        for req in mapped_reqs:
            if not req.declared_size:
                continue

            declared_pt: Optional[float] = None
            mp = _PT_FROM_REQ_RE.search(req.declared_size)
            if mp:
                declared_pt = float(mp.group(1))
            else:
                mp2 = _MM_FROM_REQ_RE.search(req.declared_size)
                if mp2:
                    declared_pt = round(float(mp2.group(1)) * 2.835, 1)

            if declared_pt is None:
                continue

            verdict = "PASS" if declared_pt >= min_pt else "FAIL"
            cert = (
                "HIGH" if req.distance < 0.05 else
                "MED" if req.distance < 0.10 else "LOW"
            )
            verdicts.append({
                "rule_item": item,
                "rule_excerpt": desc[:80],
                "min_required_pt": min_pt,
                "target_text": req.target_text[:60],
                "declared_pt": declared_pt,
                "callout_raw": req.callout_raw,
                "verdict": verdict,
                "certainty": cert,
                "distance": round(req.distance, 4),
            })

    return verdicts


# ---------------------------------------------------------------------------
# Category batch helpers
# ---------------------------------------------------------------------------

def _build_category_system_prompt(category: str, country: str) -> str:
    """Build a focused system prompt for a single category batch."""
    guidance = _CATEGORY_GUIDANCE.get(category, _CATEGORY_GUIDANCE["UNCATEGORISED"])
    return (
        f"You are performing a focused SRA compliance audit for the {country} market.\n\n"
        f"{guidance}\n\n"
        "General rules for this audit batch:\n"
        "  • Evaluate EVERY rule listed below — do not skip any.\n"
        "  • Think step by step: (1) locate the relevant label element, "
        "(2) compare against the rule, (3) state your verdict.\n"
        "  • status: PASS when clearly compliant, FAIL when clearly non-compliant, "
        "WARN when you cannot determine from OCR text alone.\n"
        "  • Be specific: quote the exact label text and the rule requirement.\n"
        "  • N/A rules (not applicable to this product) → PASS with '(N/A)' note.\n"
        "  • confidence_score: 95+ only when you can directly quote compliance or violation."
    )


def _format_rules_for_batch(rules: list[dict]) -> str:
    """Format a list of rule dicts into numbered text for the LLM prompt."""
    lines = []
    for i, r in enumerate(rules, 1):
        rule_text = r.get("rule_logic") or r.get("description") or str(r)
        lines.append(f"{i}. {rule_text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class Agent3Checklist(BaseAgent):
    """Master Checklist Agent -- SRA checklist audit with category-grouped batching."""

    AGENT_NAME = AgentName.CHECKLIST

    def _build_prompt(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
    ) -> tuple[str, str]:
        """Retained for base-class interface compliance; not used in _run_agent."""
        country = vision_output.country.value
        checklist_text = bq_context.get("checklist_rules", "(No checklist rules loaded.)")
        system_prompt = _build_category_system_prompt("UNCATEGORISED", country)
        user_prompt = (
            f"## Artwork Label Text\n{vision_output.full_text or '(empty)'}\n\n"
            f"## Checklist Rules\n{checklist_text}"
        )
        return system_prompt, user_prompt

    async def _run_agent(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> list[SingleCheck]:
        checklist_text = bq_context.get("checklist_rules", "")
        checklist_rows = bq_context.get("_checklist_rows_raw", [])

        # ── No-data path ──────────────────────────────────────────────────────
        if not checklist_text or checklist_text.strip() == "(No records found.)":
            font_verdicts = _precompute_checklist_font_checks(
                [], vision_output.mapped_requirements
            )
            checks: list[SingleCheck] = [
                self._no_data_check("SRA Checklist", vision_output.country.value)
            ]
            for v in font_verdicts:
                checks.append(SingleCheck(
                    mandate=f"Font size (checklist) -- {v['target_text']}",
                    observations=(
                        f"Declared {v['declared_pt']}pt via {v['callout_raw']!r}. "
                        f"No BQ minimum available; certainty={v['certainty']}."
                    ),
                    status=ComplianceStatus.WARN,
                    confidence_score=60.0,
                    reasoning="No checklist rules in BQ. Populate via checklist_compiler.",
                ))
            return checks

        # ── Pre-compute font verdicts (used in TYPOGRAPHY batch) ───────────────
        font_verdicts = _precompute_checklist_font_checks(
            checklist_rows, vision_output.mapped_requirements
        )
        fv_summary = (
            "\n".join(
                f"  [{v['verdict']}] Rule {v['rule_item']}: "
                f"'{v['target_text']}' declared={v['declared_pt']}pt "
                f">= min {v['min_required_pt']}pt? "
                f"certainty={v['certainty']} dist={v['distance']}"
                for v in font_verdicts
            ) or "  (No font-size callouts detected on this artwork.)"
        )

        # ── Group rules by category ────────────────────────────────────────────
        category_groups: dict[str, list[dict]] = defaultdict(list)
        for row in checklist_rows:
            cat = (row.get("category") or "UNCATEGORISED").upper()
            # Normalise legacy values to current RuleCategory enum members
            if cat not in _CATEGORY_PRIORITY:
                cat = "UNCATEGORISED"
            category_groups[cat].append(row)

        total_rules = sum(len(v) for v in category_groups.values())
        logger.info(
            "[Agent3] %s — %d rules across %d categories: %s",
            image_name,
            total_rules,
            len(category_groups),
            {k: len(v) for k, v in category_groups.items()},
        )

        # ── Process each category batch (priority order) ───────────────────────
        all_checks: list[SingleCheck] = []

        sorted_cats = sorted(
            category_groups.keys(),
            key=lambda c: _CATEGORY_PRIORITY.index(c) if c in _CATEGORY_PRIORITY
                          else len(_CATEGORY_PRIORITY),
        )

        for category in sorted_cats:
            rules = category_groups[category]
            logger.info(
                "[Agent3] Processing %s batch (%d rules) for %s",
                category, len(rules), image_name,
            )

            system_prompt = _build_category_system_prompt(
                category, vision_output.country.value
            )
            user_prompt = self._build_category_user_prompt(
                category, rules, vision_output, fv_summary, bq_context
            )

            try:
                result = await self._invoke_structured(system_prompt, user_prompt)
                batch_checks = result.checks
                logger.info(
                    "[Agent3] %s batch produced %d check(s).",
                    category, len(batch_checks),
                )
                all_checks.extend(batch_checks)
            except Exception as exc:
                logger.error(
                    "[Agent3] %s batch FAILED for %s: %s",
                    category, image_name, exc,
                )
                # Partial success — add a WARN placeholder so the report shows a gap
                all_checks.append(SingleCheck(
                    mandate=f"[{category}] Batch processing error",
                    observations=f"This category batch failed: {str(exc)[:200]}",
                    status=ComplianceStatus.WARN,
                    confidence_score=0.0,
                    reasoning="Agent batch error — retry or review logs.",
                    hitl_required=True,
                ))

        # ── Inject font verdicts missed by the TYPOGRAPHY LLM ────────────────
        llm_mandates = {c.mandate.lower() for c in all_checks}
        for v in font_verdicts:
            key = f"rule {v['rule_item']}".lower()
            if not any(key in m for m in llm_mandates):
                all_checks.append(SingleCheck(
                    mandate=f"Font size rule {v['rule_item']}: {v['target_text']}",
                    observations=(
                        f"Pre-computed: {v['declared_pt']}pt declared, "
                        f"{v['min_required_pt']}pt required -> {v['verdict']}. "
                        f"Association certainty: {v['certainty']}."
                    ),
                    status=(
                        ComplianceStatus.PASS
                        if v["verdict"] == "PASS" else ComplianceStatus.FAIL
                    ),
                    confidence_score=97.0 if v["certainty"] == "HIGH" else 82.0,
                    reasoning=(
                        f"Deterministic comparison: {v['declared_pt']}pt "
                        f"{'>=' if v['verdict'] == 'PASS' else '<'} "
                        f"{v['min_required_pt']}pt minimum. "
                        f"Callout '{v['callout_raw']}' at distance {v['distance']} (normalised)."
                    ),
                ))

        logger.info(
            "[Agent3] %s — completed: %d total check(s) across %d batches.",
            image_name, len(all_checks), len(sorted_cats),
        )
        return all_checks

    def _build_category_user_prompt(
        self,
        category: str,
        rules: list[dict],
        vision_output: VisionPreProcessingOutput,
        fv_summary: str,
        bq_context: dict[str, Any],
    ) -> str:
        """
        Build the user-side prompt for a single category batch.

        For TYPOGRAPHY: injects pre-computed font verdicts as ground truth.
        For REGIONAL_TRANSLATIONS: injects product spec content for translation verification.
        """
        country = vision_output.country.value
        rules_text = _format_rules_for_batch(rules)

        # Base sections (always present)
        sections: list[str] = [
            f"## Artwork Label Text\n{vision_output.full_text or '(empty)'}",
            f"## Country\n{country}",
        ]

        # Category-specific context injections
        if category == RuleCategory.TYPOGRAPHY.value:
            sections.append(
                f"## Pre-computed Font-Size Verdicts (ground truth — do not contradict)\n"
                f"{fv_summary}"
            )

        elif category == RuleCategory.REGIONAL_TRANSLATIONS.value:
            spec_text = bq_context.get("product_spec", "")
            if spec_text and spec_text.strip() not in ("(No records found.)", ""):
                sections.append(
                    f"## Approved Product Spec (English reference for translation verification)\n"
                    f"{spec_text[:3000]}"
                )
            else:
                sections.append(
                    "## Product Spec\n"
                    "(No product spec loaded — translation accuracy check limited to OCR text only. "
                    "Run specs_compiler.py to enable full translation verification.)"
                )

        # Rules for this batch
        sections.append(
            f"## {category} Rules — Evaluate ALL {len(rules)} rule(s) below\n"
            f"{rules_text}"
        )

        # Chain-of-thought task instruction
        sections.append(
            "## Task\n"
            f"Evaluate each of the {len(rules)} {category} rule(s) above against the artwork label.\n"
            "For each rule, think step by step:\n"
            "  Step 1 — Identify the relevant label element or text.\n"
            "  Step 2 — Compare it against the rule requirement.\n"
            "  Step 3 — State your verdict: PASS / FAIL / WARN.\n\n"
            "Produce exactly one SingleCheck per rule.\n"
            "  mandate     = the rule text (quote it)\n"
            "  observations = what you found on the label\n"
            "  status      = PASS / FAIL / WARN"
        )

        return "\n\n".join(sections)
