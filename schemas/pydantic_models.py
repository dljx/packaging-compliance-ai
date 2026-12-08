"""
Pydantic v2 models for LabelCheck AI agent I/O and the final CSV output schema.

Model hierarchy:
  VisionPreProcessing  → shared input fed to all 6 agents
  Agent[1-6]Result     → per-agent structured output
  ComplianceReportRow  → the canonical 12-column CSV row (project spec p.13 sample report)
  ComplianceReport     → full report = List[ComplianceReportRow] + run metadata
  OrchestratorInput    → trigger payload from GCS event / Cloud Function
  OrchestratorOutput   → final aggregated result returned by main.py

Compiler models (for Phase 1 async compilers):
  RawWebScrapeRecord   → maps to Raw_Web_Scrapes BQ table
  ActiveWebRule        → maps to Web_Rules BQ table
  ChecklistRule        → maps to Checklist_Rules BQ table
  ProductSpec          → maps to Product_Specs BQ table
  CompetitionRecord    → maps to Competition_DB BQ table
"""

from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Shared enumerations
# ---------------------------------------------------------------------------

class ComplianceStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN"
    SYSTEM_ERROR = "SYSTEM_ERROR - Pending Retry"


class OverallStatus(str, Enum):
    COMPLIANT = "COMPLIANT"
    NON_COMPLIANT = "NON_COMPLIANT"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"


class AgentName(str, Enum):
    OCR = "Agent_1_OCR"
    WEBSITE = "Agent_2_Website"
    CHECKLIST = "Agent_3_Checklist"
    SPECS = "Agent_4_Specs"
    COMPETITION = "Agent_5_Competition"
    INSIGHTS = "Agent_6_Insights"


class Country(str, Enum):
    SG = "SG"  # Singapore
    MY = "MY"  # Malaysia
    TH = "TH"  # Thailand
    KH = "KH"  # Cambodia
    VN = "VN"  # Vietnam
    CN = "CN"  # China


class RuleCategory(str, Enum):
    """
    Functional category for a compliance rule.

    Used in both Checklist_Rules and Web_Rules BQ tables to enable
    category-grouped batching in Agent 3 (Checklist) and Agent 2 (Website).

    When a rule is ambiguous, assign the most specific applicable category.
    Use LEGAL_LINES for mandatory declarations that do not fit a more specific category.
    """
    TYPOGRAPHY          = "TYPOGRAPHY"           # Font size, weight, formatting mandates
    WARNINGS            = "WARNINGS"             # Mandatory warning statements / advisory notices
    LOGOS               = "LOGOS"                # Required regulatory logos / certification marks
    INGREDIENTS_NIP     = "INGREDIENTS_NIP"      # NIP table, ingredient list, allergen declarations
    LEGAL_LINES         = "LEGAL_LINES"          # Origin, manufacturer, importer, lot code, BBD
    STORAGE_USAGE       = "STORAGE_USAGE"        # Storage conditions, serving/handling instructions
    REGIONAL_TRANSLATIONS = "REGIONAL_TRANSLATIONS"  # Bilingual / local-language requirements
    CLAIMS_MARKETING    = "CLAIMS_MARKETING"     # Health claims, nutrition claims, marketing copy


# ---------------------------------------------------------------------------
# Vision Pre-Processing Models
# (output of core/vision_prep.py — shared input to all agents)
# ---------------------------------------------------------------------------

class BoundingBox(BaseModel):
    """Normalised bounding box from Cloud Vision API (0.0–1.0 coordinates)."""
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2)


class TextAnnotation(BaseModel):
    """Single Cloud Vision text block with its spatial metadata."""
    text: str
    bounding_box: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    associated_callout: Optional[str] = Field(
        default=None,
        description=(
            "Nearest callout annotation (e.g. '8pt', '≥1.2mm') determined by "
            "bounding box centroid distance — see core/vision_prep.py."
        ),
    )
    is_duplicate: bool = Field(
        default=False,
        description="True if flagged as cylindrical wrap-around duplicate by fuzzy dedup.",
    )


class LogoDetection(BaseModel):
    """Cloud Vision LOGO_DETECTION result."""
    description: str
    score: float = Field(ge=0.0, le=1.0)
    bounding_box: BoundingBox


class MappedRequirement(BaseModel):
    """
    A single font-size / typography requirement linked to its target text block.

    Produced by VisionProcessor._build_mapped_requirements().
    Agents use this list to verify declared font sizes against regulatory minimums
    without needing to re-derive spatial relationships from raw coordinates.

    Example (annotated design comp):
        target_text   = "Flavoured Drink / Minuman Berperisa"
        declared_size = "10pt / Ht 2.5mm"
        declared_font = "Univers LT Std/67 BoldCn"
        callout_raw   = "Univers LT Std/67 BoldCn | 10pt / Ht 2.5mm"
    """
    target_text: str = Field(description="Text of the content block the callout points to.")
    declared_size: Optional[str] = Field(
        default=None,
        description="Extracted size spec (e.g. '10pt', 'Ht 2.5mm').",
    )
    declared_font: Optional[str] = Field(
        default=None,
        description="Extracted font name (e.g. 'Univers LT Std/67 BoldCn').",
    )
    callout_raw: str = Field(description="Full raw text of the annotation callout block.")
    target_bounding_box: BoundingBox = Field(
        description="Normalised bounding box of the target content block."
    )
    distance: float = Field(
        description="Euclidean distance (normalised coords) from callout centroid to target bbox edge."
    )


class VisionPreProcessingOutput(BaseModel):
    """
    Canonical output from core/vision_prep.py.
    This is the shared context object passed into every agent's run() method.
    """
    image_gcs_path: str = Field(description="GCS URI or local path of the source artwork image.")
    country: Country
    product_sku: Optional[str] = None
    product_type: Optional[str] = "ALL"
    run_id: str = Field(description="Orchestrator run UUID — links to Audit_Log.")

    # Raw Cloud Vision results
    raw_text_annotations: list[TextAnnotation] = Field(
        description="All text blocks returned by DOCUMENT_TEXT_DETECTION."
    )
    logo_detections: list[LogoDetection] = Field(default_factory=list)

    # Post-processed outputs
    deduplicated_text_blocks: list[TextAnnotation] = Field(
        description="Text blocks after cylindrical-wrap deduplication via fuzzy matching."
    )
    mapped_requirements: list[MappedRequirement] = Field(
        default_factory=list,
        description=(
            "Annotation callouts spatially linked to their target content blocks. "
            "Primary input for Agent 1 (OCR / font-size compliance)."
        ),
    )
    full_text: str = Field(
        description="Flat concatenated string of all deduplicated non-annotation text — LLM input."
    )
    ocr_extraction_confidence: float = Field(
        ge=0.0, le=1.0,
        description="Mean confidence across all deduplicated text annotations.",
    )


# ---------------------------------------------------------------------------
# Orchestrator Input
# ---------------------------------------------------------------------------

class OrchestratorInput(BaseModel):
    """
    Trigger payload delivered by the GCS event → Cloud Function → main.py.
    Mirrors the three fields from the signed-URL upload API (project spec p.17).
    """
    image_gcs_path: str = Field(description="Full GCS URI of the uploaded artwork.")
    country: Country = Field(description="Target compliance market.")
    user_email: str = Field(description="FMCG Client user email for result notification.")
    product_sku: Optional[str] = Field(
        default=None,
        description="Optional SKU for Specs Agent lookup. Derived from filename if omitted.",
    )
    run_id: Optional[str] = Field(
        default=None,
        description="Auto-generated uuid4 if not provided by the caller.",
    )


# ---------------------------------------------------------------------------
# Per-Agent Result Models
# ---------------------------------------------------------------------------

class SingleCheck(BaseModel):
    """One atomic compliance check performed by any agent."""
    mandate: str = Field(description="The rule or requirement being evaluated.")
    observations: str = Field(description="What the agent observed in the artwork.")
    status: ComplianceStatus
    confidence_score: float = Field(
        ge=0.0, le=100.0,
        description="Agent's self-assessed confidence (0–100%).",
    )
    spell_check: Optional[bool] = Field(
        default=None,
        description="True = spelling verified correct. None = not applicable for this check.",
    )
    reasoning: str = Field(description="Detailed reasoning and actionable recommendation.")
    citation_links: Optional[str] = Field(
        default=None,
        description="URL(s) to the source regulatory page backing this check.",
    )
    hitl_required: bool = Field(
        default=False,
        description="True if confidence_score < 95 or status is a critical FAIL.",
    )

    @model_validator(mode="after")
    def auto_flag_hitl(self) -> "SingleCheck":
        """Auto-flag HITL for low-confidence or critical findings."""
        if self.confidence_score < 95.0 or self.status == ComplianceStatus.FAIL:
            object.__setattr__(self, "hitl_required", True)
        return self


class AgentResult(BaseModel):
    """Structured output from a single agent run."""
    agent_name: AgentName
    checks: list[SingleCheck] = Field(default_factory=list)
    run_status: str = Field(
        description="SUCCESS | SYSTEM_ERROR | PARTIAL. Set by orchestrator retry logic."
    )
    error_message: Optional[str] = None
    duration_seconds: Optional[float] = None


# Individual typed aliases — used for strict per-agent validation if needed.
Agent1OCRResult = AgentResult
Agent2WebsiteResult = AgentResult
Agent3ChecklistResult = AgentResult
Agent4SpecsResult = AgentResult
Agent5CompetitionResult = AgentResult
Agent6InsightsResult = AgentResult


# ---------------------------------------------------------------------------
# Final 12-Column CSV Output (project spec p.13 Sample Report)
# ---------------------------------------------------------------------------

class ComplianceReportRow(BaseModel):
    """
    One row of the final compliance CSV report.
    Columns match the project spec Page 13 sample report exactly — all 12 fields.
    """

    # Columns 1–3: Identity
    image_name: str = Field(description="Filename of the uploaded artwork image.")
    country: str = Field(description="ISO country code this check was run against.")
    source: str = Field(description="Agent that produced this row (AgentName value).")

    # Column 4: The rule
    mandate: str = Field(description="The specific regulatory rule or requirement checked.")

    # Column 5: What was observed
    observations: str = Field(
        description="Agent's analysis of the artwork against the mandate."
    )

    # Column 6: Verdict
    status: ComplianceStatus

    # Column 7: Confidence
    confidence_score: float = Field(
        ge=0.0, le=100.0,
        description="0–100 percentage. Rows below 95 are auto-flagged for HITL.",
    )

    # Column 8: UAT golden dataset comparison flag
    golden_data_verification_flag: Optional[bool] = Field(
        default=None,
        description=(
            "True if this check was validated against the Golden Dataset. "
            "None until the Golden Dataset is created (post-MVP UAT step)."
        ),
    )

    # Column 9: Spell check indicator
    spell_check: Optional[bool] = Field(
        default=None,
        description="True = spelling verified. False = error found. None = N/A.",
    )

    # Column 10: Human-in-the-Loop trigger
    hitl_required: bool = Field(
        description="True if human review is required (auto-set by confidence < 95 rule)."
    )

    # Column 11: Full reasoning + recommendation
    reasoning: str = Field(
        description="Detailed explanation and actionable corrective recommendation."
    )

    # Column 12: Source citation
    citation_links: Optional[str] = Field(
        default=None,
        description="URL(s) to the regulatory source that informed this check.",
    )

    @classmethod
    def from_single_check(
        cls,
        check: SingleCheck,
        image_name: str,
        country: str,
        agent_name: AgentName,
    ) -> "ComplianceReportRow":
        """Convenience constructor to promote a SingleCheck into a report row."""
        return cls(
            image_name=image_name,
            country=country,
            source=agent_name.value,
            mandate=check.mandate,
            observations=check.observations,
            status=check.status,
            confidence_score=check.confidence_score,
            golden_data_verification_flag=None,
            spell_check=check.spell_check,
            hitl_required=check.hitl_required,
            reasoning=check.reasoning,
            citation_links=check.citation_links,
        )

    @classmethod
    def system_error_row(
        cls,
        image_name: str,
        country: str,
        agent_name: AgentName,
        error_message: str = "Unknown error",
    ) -> "ComplianceReportRow":
        """
        Creates a placeholder row for a failed agent (Partial Success pattern).
        project spec requirement: failed agent column marked as 'SYSTEM_ERROR - Pending Retry'.
        """
        return cls(
            image_name=image_name,
            country=country,
            source=agent_name.value,
            mandate="N/A — Agent did not complete",
            observations=f"Agent failed: {error_message[:300]}",
            status=ComplianceStatus.SYSTEM_ERROR,
            confidence_score=0.0,
            golden_data_verification_flag=None,
            spell_check=None,
            hitl_required=True,
            reasoning="Investigate agent logs. Manual compliance check required for this domain.",
            citation_links=None,
        )


class ComplianceReport(BaseModel):
    """
    Full compliance report for one orchestrator run.
    Contains all agent rows plus top-level metadata.
    """
    run_id: str
    image_name: str
    image_gcs_path: str
    country: str
    user_email: Optional[str] = None
    product_sku: Optional[str] = None
    overall_status: Optional[OverallStatus] = None  # derived by model_validator if not set
    rows: list[ComplianceReportRow]
    csv_gcs_path: Optional[str] = Field(
        default=None,
        description="GCS URI where the CSV was uploaded after generation.",
    )
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    duration_seconds: Optional[float] = None

    @model_validator(mode="after")
    def derive_overall_status(self) -> "ComplianceReport":
        """
        Derive overall_status from rows if not explicitly set:
        - Any FAIL → NON_COMPLIANT  (project spec: "if any one item is not adhered to → non-compliant")
        - Any SYSTEM_ERROR → PARTIAL_SUCCESS
        - All PASS/WARN → COMPLIANT
        """
        if self.overall_status is not None:
            return self
        statuses = {r.status for r in self.rows}
        if ComplianceStatus.FAIL in statuses:
            object.__setattr__(self, "overall_status", OverallStatus.NON_COMPLIANT)
        elif ComplianceStatus.SYSTEM_ERROR in statuses:
            object.__setattr__(self, "overall_status", OverallStatus.PARTIAL_SUCCESS)
        else:
            object.__setattr__(self, "overall_status", OverallStatus.COMPLIANT)
        return self

    def to_audit_log_payload(self) -> dict[str, Any]:
        """Serialise this report into the Audit_Log.full_report_json format."""
        return {
            "run_id": self.run_id,
            "image_gcs_path": self.image_gcs_path,
            "user_email": self.user_email,
            "country": self.country,
            "product_sku": self.product_sku,
            "overall_status": self.overall_status.value,
            "csv_gcs_path": self.csv_gcs_path,
            "generated_at": self.generated_at.isoformat(),
            "duration_seconds": self.duration_seconds,
            "full_report_json": json.dumps(
                [r.model_dump(mode="json") for r in self.rows]
            ),
        }


# ---------------------------------------------------------------------------
# OrchestratorOutput
# ---------------------------------------------------------------------------

class OrchestratorOutput(BaseModel):
    """Final return value of main.py — includes report + all raw agent results."""
    run_id: str
    report: ComplianceReport
    agent_results: list[AgentResult]
    overall_status: OverallStatus


# ---------------------------------------------------------------------------
# Phase 1 Compiler Models
# (data contracts for web_compiler.py, checklist_compiler.py, specs_compiler.py)
# ---------------------------------------------------------------------------

class RawWebScrapeRecord(BaseModel):
    """Maps to Raw_Web_Scrapes BQ table. Produced by web_compiler.py."""
    scrape_id: str
    scrape_batch_id: str = Field(
        description="Format: YYYY-WWW-<ISO_COUNTRY> e.g. '2026-W15-SG'."
    )
    source_url: str
    agency: Optional[str] = None
    timestamp: datetime
    parent: Optional[str] = None
    title: Optional[str] = None
    content_markdown: Optional[str] = None
    metadata: Optional[str] = None
    image_src: Optional[str] = None
    image_ref: Optional[str] = None
    country: Country
    language: Optional[str] = None
    version: Optional[str] = None


class ActiveWebRule(BaseModel):
    """Maps to Web_Rules BQ table. Produced by web_compiler.py after HITL approval."""
    rule_id: str
    source_url: Optional[str] = None
    source_scrape_id: Optional[str] = None
    country: Country
    actionable_rule: str
    category: Optional[RuleCategory] = None
    reference_image_gcs: Optional[str] = None
    is_active: bool = True
    approved_by: Optional[str] = None
    approval_timestamp: Optional[datetime] = None
    inserted_at: datetime = Field(default_factory=datetime.utcnow)


class HITLEmailPayload(BaseModel):
    """
    Payload sent to FMCG Client approvers when web_compiler detects a diff.
    Contains the old rule, proposed new rule, and an approval token.
    """
    scrape_id: str
    country: Country
    source_url: str
    previous_rule: Optional[str] = Field(
        default=None, description="None for net-new rules."
    )
    proposed_rule: str
    diff_summary: str = Field(description="Human-readable description of what changed.")
    approval_token: str = Field(description="Signed token for the approve/reject endpoint.")
    expires_at: datetime


class ChecklistRule(BaseModel):
    """Maps to Checklist_Rules BQ table. Produced by checklist_compiler.py."""
    rule_id: str
    country: Country
    rule_logic: str
    is_active: bool = True
    checklist_version: Optional[str] = None
    source_document_gcs: Optional[str] = None
    product_type: Optional[str] = "ALL"
    category: Optional[RuleCategory] = None
    inserted_at: datetime = Field(default_factory=datetime.utcnow)


class ProductSpec(BaseModel):
    """Maps to Product_Specs BQ table. Produced by specs_compiler.py."""
    spec_id: str
    product_sku: str
    nip_json: Optional[str] = Field(
        default=None,
        description="JSON-serialised NIP dict. Keys: energy_kcal, protein_g, fat_g, etc.",
    )
    mandatory_claims: list[str] = Field(default_factory=list)
    is_active: bool = True
    source_document_gcs: Optional[str] = None
    inserted_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("nip_json")
    @classmethod
    def validate_nip_json(cls, v: Optional[str]) -> Optional[str]:
        """Ensure nip_json is valid JSON if provided."""
        if v is not None:
            try:
                json.loads(v)
            except json.JSONDecodeError as exc:
                raise ValueError(f"nip_json must be valid JSON: {exc}") from exc
        return v


class CompetitionRecord(BaseModel):
    """Maps to Competition_DB BQ table. Produced by a future competition compiler."""
    doc_id: str
    product_name: Optional[str] = None
    brand: Optional[str] = None
    country: Country
    claim_type: Optional[str] = None
    claim_text: str
    source_gcs: Optional[str] = None
    is_active: bool = True
    inserted_at: datetime = Field(default_factory=datetime.utcnow)
