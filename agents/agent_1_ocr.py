"""
agents/agent_1_ocr.py -- The Semantic Reconstructor

Responsibilities
----------------
1. Multimodal spell-check: sends the artwork image + raw OCR text to Gemini 2.5
   Flash and asks it to identify and correct OCR hallucinations (e.g. "5ugar"
   -> "Sugar", garbled Thai characters, fused Malay words).

2. Font-size compliance: uses the MappedRequirement list produced by
   core/vision_prep.py to verify that every declared font size meets the
   minimum size mandated by relevant regulatory rules.

3. Overall OCR confidence assessment: reports mean confidence and flags any
   blocks with confidence < 0.85 for human review.

Two-phase LLM approach
-----------------------
Phase A (multimodal): image + OCR text -> free-form analysis of visual
  fidelity, OCR errors, and corrections identified by eye.
Phase B (structured): analysis text + prompt -> list[SingleCheck] JSON.

This split avoids the brittleness of combining image input + strict JSON
schema into a single multimodal call.

No BQ context is needed by this agent (it works from the VisionPreProcessingOutput
and the image itself).  The bq_context dict is accepted but ignored.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from agents._base import BaseAgent, AgentLLMOutput
from schemas.pydantic_models import (
    AgentName,
    ComplianceStatus,
    MappedRequirement,
    SingleCheck,
    VisionPreProcessingOutput,
)

_COUNTRY_LONG = {
    "SG": "Singapore", "MY": "Malaysia", "TH": "Thailand",
    "KH": "Cambodia", "VN": "Vietnam", "CN": "China",
}

# Minimum font-size rules per country (pt) for common label elements.
# These are deterministic defaults; Agent 3 will do the full rule-by-rule check.
_MIN_PT_DEFAULTS: dict[str, float] = {
    "SG": 1.5,
    "MY": 4.0,
    "TH": 2.0,
    "KH": 3.0,
    "VN": 3.0,
    "CN": 3.0,
}


def _load_image_bytes(image_gcs_path: str) -> tuple[Optional[bytes], str]:
    """
    Load image bytes from a local path or GCS URI.
    PDFs are rasterised to PNG (page 1, 150 DPI) via PyMuPDF so that
    multimodal LLM calls always receive a valid raster image.

    Returns (bytes, mime_type) or (None, "image/jpeg") on failure.
    """
    if image_gcs_path.startswith("mock://"):
        return None, "image/jpeg"

    raw: Optional[bytes] = None

    if image_gcs_path.startswith("gs://"):
        try:
            from google.cloud import storage as gcs
            path_part = image_gcs_path[5:]
            bucket_name, _, blob_name = path_part.partition("/")
            client = gcs.Client()
            raw = client.bucket(bucket_name).blob(blob_name).download_as_bytes()
        except Exception:
            return None, "image/jpeg"
    else:
        try:
            with open(image_gcs_path, "rb") as fh:
                raw = fh.read()
        except OSError:
            return None, "image/jpeg"

    # Rasterise PDF → PNG so multimodal LLMs receive a valid raster format
    if image_gcs_path.lower().endswith(".pdf") and raw is not None:
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(stream=raw, filetype="pdf")
            page = doc.load_page(0)
            mat = fitz.Matrix(150 / 72, 150 / 72)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            return pix.tobytes("png"), "image/png"
        except Exception:
            return None, "image/jpeg"

    return raw, "image/jpeg"


def _precompute_font_verdicts(
    mapped_reqs: list[MappedRequirement],
    country: str,
) -> list[dict]:
    """
    Deterministically evaluate declared font sizes against the country minimum.

    Returns a list of pre-computed dicts that are embedded in the LLM prompt
    as ground-truth facts -- the LLM confirms interpretation but cannot
    contradict these numeric verdicts.
    """
    min_pt = _MIN_PT_DEFAULTS.get(country, 4.0)
    pt_re = re.compile(r"(\d+(?:\.\d+)?)\s*pt", re.I)
    mm_re = re.compile(r"(\d+(?:\.\d+)?)\s*mm", re.I)
    verdicts = []

    for req in mapped_reqs:
        if not req.declared_size:
            continue

        declared_pt: Optional[float] = None
        m = pt_re.search(req.declared_size)
        if m:
            declared_pt = float(m.group(1))
        else:
            m2 = mm_re.search(req.declared_size)
            if m2:
                # Rough pt conversion: 1mm ≈ 2.835pt
                declared_pt = round(float(m2.group(1)) * 2.835, 1)

        if declared_pt is None:
            continue

        verdict = "PASS" if declared_pt >= min_pt else "FAIL"
        cert_label = (
            "HIGH" if req.distance < 0.05 else
            "MED" if req.distance < 0.10 else "LOW"
        )
        verdicts.append({
            "target_text": req.target_text[:60],
            "declared_pt": declared_pt,
            "min_required_pt": min_pt,
            "verdict": verdict,
            "callout_raw": req.callout_raw,
            "association_certainty": cert_label,
        })

    return verdicts


class Agent1OCR(BaseAgent):
    """Semantic Reconstructor -- OCR quality, spell-check, font-size compliance."""

    AGENT_NAME = AgentName.OCR

    def _build_prompt(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
    ) -> tuple[str, str]:
        country = vision_output.country.value
        country_long = _COUNTRY_LONG.get(country, country)
        font_verdicts = _precompute_font_verdicts(
            vision_output.mapped_requirements, country
        )
        min_pt = _MIN_PT_DEFAULTS.get(country, 4.0)

        font_verdict_text = ""
        if font_verdicts:
            rows = "\n".join(
                f"  [{v['verdict']}] {v['target_text']!r}  "
                f"declared={v['declared_pt']}pt  min={v['min_required_pt']}pt  "
                f"certainty={v['association_certainty']}  callout={v['callout_raw']!r}"
                for v in font_verdicts
            )
            font_verdict_text = f"""
## Pre-computed Font-Size Verdicts (deterministic -- do not contradict)
Minimum font size for {country_long}: {min_pt}pt
{rows}
"""
        else:
            font_verdict_text = (
                "## Font-Size Verdicts\n"
                "(No annotation callouts detected -- artwork has no annotation layer "
                "or has_annotation_layer=False was used during preprocessing.)"
            )

        low_conf = [
            b for b in vision_output.deduplicated_text_blocks
            if b.confidence < 0.85
        ]
        low_conf_text = (
            "\n".join(f"  - {b.text[:80]!r}  conf={b.confidence:.2f}" for b in low_conf[:20])
            or "  (none)"
        )

        system_prompt = f"""You are a multilingual OCR quality validator and semantic reconstructor
for food packaging compliance at FoodCo Ltd.

Your role:
1. Identify and flag OCR hallucinations (characters, words or numbers that are
   visually plausible but semantically wrong based on food labelling context).
2. Perform spell-check on all languages present in the label text (English and
   any local market language: Malay, Thai, Vietnamese, Khmer, Chinese, etc.).
3. Confirm or dispute the pre-computed font-size verdicts using your visual analysis.
4. Assess overall OCR extraction quality.

Rules:
- Be specific: cite the exact text string and the error.
- For font-size checks: trust the pre-computed verdicts; only flag WARN/FAIL if
  your visual inspection reveals a discrepancy not captured in the data.
- OCR confidence < 0.85 means high risk of hallucination -- always verify those blocks.
- Return one SingleCheck per distinct finding.  Do not merge unrelated findings.
- confidence_score: your certainty that your verdict is correct (0-100).
- For spell_check field: True = confirmed correct, False = error found, None = N/A."""

        user_prompt = f"""## Artwork Metadata
Image: {vision_output.image_gcs_path}
Country: {country_long} ({country})
Product SKU: {vision_output.product_sku or "Unknown"}
OCR extraction confidence: {vision_output.ocr_extraction_confidence:.2%}

## Deduplicated OCR Text (full label content)
{vision_output.full_text or "(empty)"}

## Low-Confidence OCR Blocks (confidence < 0.85)
{low_conf_text}

{font_verdict_text}

## Task
1. Review the OCR text for hallucinations and spelling errors.  Produce one check
   per finding with a corrected version in the observations field.
2. For each pre-computed font-size verdict, produce one SingleCheck confirming or
   disputing the verdict based on your visual analysis.
3. Produce one check for overall OCR confidence quality.

Use mandate = the specific rule or element being checked.
Use observations = exactly what you saw vs. what it should be."""

        return system_prompt, user_prompt

    async def _run_agent(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> list[SingleCheck]:
        system_prompt, user_prompt = self._build_prompt(vision_output, bq_context)

        # Load image for multimodal Phase A (PDF auto-converted to PNG)
        image_bytes, image_mime = _load_image_bytes(vision_output.image_gcs_path)

        result = await self._invoke_multimodal_then_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_bytes=image_bytes,
            image_mime=image_mime,
        )

        # If no font checks were returned but we have pre-computed verdicts,
        # add deterministic checks directly to avoid gaps in the report.
        font_verdicts = _precompute_font_verdicts(
            vision_output.mapped_requirements, vision_output.country.value
        )
        existing_mandates = {c.mandate.lower() for c in result.checks}
        for v in font_verdicts:
            key = f"font size: {v['target_text'][:30].lower()}"
            if key not in existing_mandates:
                status = (
                    ComplianceStatus.PASS if v["verdict"] == "PASS"
                    else ComplianceStatus.FAIL
                )
                conf = 97.0 if v["association_certainty"] == "HIGH" else 85.0
                matched_req = next(
                    (r for r in vision_output.mapped_requirements
                     if r.callout_raw == v["callout_raw"]),
                    None,
                )
                dist = matched_req.distance if matched_req is not None else 0.0
                result.checks.append(SingleCheck(
                    mandate=f"Minimum font size ({v['min_required_pt']}pt) -- {v['target_text']}",
                    observations=(
                        f"Declared: {v['declared_pt']}pt via callout {v['callout_raw']!r}. "
                        f"Required minimum: {v['min_required_pt']}pt."
                    ),
                    status=status,
                    confidence_score=conf,
                    reasoning=(
                        f"Deterministic comparison: {v['declared_pt']}pt "
                        f"{'>=' if v['verdict'] == 'PASS' else '<'} "
                        f"{v['min_required_pt']}pt minimum. "
                        f"Association certainty: {v['association_certainty']} "
                        f"(distance={dist:.4f})."
                    ),
                    hitl_required=v["association_certainty"] == "LOW",
                ))

        return result.checks
