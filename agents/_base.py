"""
agents/_base.py -- BaseAgent shared by all 6 runtime compliance agents.

Every agent follows the same lifecycle:
  1. Receive VisionPreProcessingOutput + pre-fetched BQ context dict
  2. Build a structured prompt (system + user messages)
  3. Call Gemini 2.5 Flash via ChatVertexAI with structured output
  4. Map LLM output -> list[SingleCheck]
  5. Return AgentResult (wraps checks + timing + error state)

BQ context is pre-fetched by the orchestrator before agents are spawned,
so agents never block the event loop with BQ I/O.

Retry policy (tenacity)
-----------------------
LLM calls are wrapped with @retry(stop=stop_after_attempt(5),
wait=wait_exponential(multiplier=2, min=2, max=60),
retry=retry_if_exception_type((ResourceExhausted, GoogleAPICallError))).
Exponential backoff: 2s, 4s, 8s, 16s, 32s — targets ResourceExhausted (429)
and transient GoogleAPICallError (503) from Vertex AI.
After 5 failures the agent returns a SYSTEM_ERROR AgentResult rather than
crashing the orchestrator (partial-success pattern, project spec requirement).

Targeted Batching
-----------------
Agents 2 and 3 may receive 60-120 rules from BQ. Passing all rules in a
single prompt risks context overflow and degraded LLM accuracy.

_run_batched_checks() splits rules into RULE_BATCH_SIZE chunks (default 25)
and runs one LLM call per chunk in parallel via asyncio.gather.
Results are merged into a single list[SingleCheck].

Batch size tuning:
  - Smaller (15-20): more LLM calls, lower per-call token count, higher accuracy
  - Larger (30-40):  fewer LLM calls, faster, risk of rule-bleeding at end of window
  - Default 25 balances accuracy and throughput at current Gemini Flash context limits.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any, Optional

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

try:
    from google.cloud import bigquery
    from google.api_core.exceptions import GoogleAPICallError, ResourceExhausted
    _BQ_AVAILABLE = True
except ImportError:
    _BQ_AVAILABLE = False
    GoogleAPICallError = Exception  # type: ignore
    ResourceExhausted = Exception   # type: ignore

try:
    from langchain_google_vertexai import ChatVertexAI
    from langchain_core.messages import HumanMessage, SystemMessage
    _LC_AVAILABLE = True
except ImportError:
    _LC_AVAILABLE = False

from schemas.pydantic_models import (
    AgentName,
    AgentResult,
    ComplianceStatus,
    SingleCheck,
    VisionPreProcessingOutput,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GEMINI_FLASH = "gemini-2.5-flash"
BQ_CONTEXT_CHAR_LIMIT = 8_000   # ~2k tokens; keeps agents within context budget
MAX_LLM_RETRIES = 5   # was 3; increased to handle 429 ResourceExhausted with 5 attempts
RULE_BATCH_SIZE = 25            # rules per LLM call in _run_batched_checks()


# ---------------------------------------------------------------------------
# Shared LLM output wrapper (all agents)
# ---------------------------------------------------------------------------

# Imported by each agent file to define their structured output schema.
# Kept here to avoid circular imports.
from pydantic import BaseModel  # noqa: E402  (post-annotation import)

class AgentLLMOutput(BaseModel):
    """Generic structured output returned by any compliance agent's LLM call."""
    checks: list[SingleCheck]


# ---------------------------------------------------------------------------
# BaseAgent
# ---------------------------------------------------------------------------

class BaseAgent(ABC):
    """
    Abstract base for all 6 LabelCheck AI compliance agents.

    Subclasses must implement:
      - AGENT_NAME  : AgentName enum value
      - _build_prompt(vision_output, bq_context) -> tuple[str, str]
        Returns (system_prompt, user_prompt).
    """

    AGENT_NAME: AgentName
    MODEL: str = GEMINI_FLASH

    def __init__(self, project_id: str) -> None:
        self.project_id = project_id
        self._llm: Optional[Any] = None

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    async def run(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],   # pre-fetched by orchestrator
        image_name: str,
    ) -> AgentResult:
        """
        Run the agent pipeline and return a structured AgentResult.

        Parameters
        ----------
        vision_output:
            Canonical pre-processed artwork object from VisionProcessor.
        bq_context:
            Dict of pre-fetched BigQuery data (key = context name, value = str).
            Populated by orchestrator before agents are spawned.
            May be empty if BQ tables have no data yet.
        image_name:
            Filename stem used in ComplianceReportRow.image_name.
        """
        t0 = time.monotonic()
        try:
            checks = await self._run_agent(vision_output, bq_context, image_name)
        except Exception as exc:
            duration = time.monotonic() - t0
            return AgentResult(
                agent_name=self.AGENT_NAME,
                checks=[],
                run_status="SYSTEM_ERROR",
                error_message=str(exc)[:500],
                duration_seconds=round(duration, 2),
            )
        duration = time.monotonic() - t0
        return AgentResult(
            agent_name=self.AGENT_NAME,
            checks=checks,
            run_status="SUCCESS",
            duration_seconds=round(duration, 2),
        )

    # ------------------------------------------------------------------ #
    #  Subclass interface                                                  #
    # ------------------------------------------------------------------ #

    @abstractmethod
    async def _run_agent(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
        image_name: str,
    ) -> list[SingleCheck]:
        """Core logic — override in each agent."""
        ...

    @abstractmethod
    def _build_prompt(
        self,
        vision_output: VisionPreProcessingOutput,
        bq_context: dict[str, Any],
    ) -> tuple[str, str]:
        """Return (system_prompt, user_prompt)."""
        ...

    # ------------------------------------------------------------------ #
    #  LLM helpers                                                         #
    # ------------------------------------------------------------------ #

    @property
    def llm(self) -> "ChatVertexAI":
        if self._llm is None:
            if not _LC_AVAILABLE:
                raise RuntimeError(
                    "langchain-google-vertexai is not installed. "
                    "Run: pip install langchain-google-vertexai"
                )
            self._llm = ChatVertexAI(
                model=self.MODEL,
                project=self.project_id,
                temperature=0,
                max_retries=2,
            )
        return self._llm

    async def _invoke_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel] = AgentLLMOutput,
    ) -> AgentLLMOutput:
        """
        Call Gemini with structured output + tenacity retry.
        Retry on transient API errors (503, rate-limits).
        """
        structured_llm = self.llm.with_structured_output(output_schema)

        @retry(
            stop=stop_after_attempt(MAX_LLM_RETRIES),
            wait=wait_exponential(multiplier=2, min=2, max=60),
            retry=retry_if_exception_type((ResourceExhausted, GoogleAPICallError)),
            reraise=True,
        )
        async def _call():
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            return await structured_llm.ainvoke(messages)

        result = await _call()
        return result if result is not None else AgentLLMOutput(checks=[])

    async def _invoke_multimodal_then_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        image_bytes: Optional[bytes],
        image_mime: str = "image/jpeg",
        output_schema: type[BaseModel] = AgentLLMOutput,
    ) -> AgentLLMOutput:
        """
        Two-phase call for Agent 1 (multimodal).

        Phase A: multimodal call (image + text) -> free-form analysis text.
        Phase B: structured call (analysis text + original prompt) -> schema.

        Splitting the phases avoids the brittleness of asking Gemini to
        simultaneously process an image AND return a strict JSON schema.
        """
        import base64

        # Phase A: multimodal analysis
        if image_bytes:
            img_b64 = base64.b64encode(image_bytes).decode()
            multimodal_content = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image_mime};base64,{img_b64}"},
                },
                {"type": "text", "text": user_prompt},
            ]
            analysis_messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=multimodal_content),
            ]

            @retry(
                stop=stop_after_attempt(MAX_LLM_RETRIES),
                wait=wait_exponential(multiplier=2, min=2, max=60),
                retry=retry_if_exception_type((ResourceExhausted, GoogleAPICallError)),
                reraise=True,
            )
            async def _phase_a():
                return await self.llm.ainvoke(analysis_messages)

            analysis_response = await _phase_a()
            analysis_text = analysis_response.content
        else:
            # No image available (mock path) — skip Phase A
            analysis_text = "(No image provided — analysis based on OCR text only.)"

        # Phase B: structured output from analysis
        structured_user = (
            f"{user_prompt}\n\n"
            f"## Visual Analysis (Phase A result)\n{analysis_text}\n\n"
            "Now produce the structured compliance checks based on the above analysis."
        )
        return await self._invoke_structured(system_prompt, structured_user, output_schema)

    # ------------------------------------------------------------------ #
    #  BQ context formatters                                               #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _rows_to_context(rows: list[dict], char_limit: int = BQ_CONTEXT_CHAR_LIMIT) -> str:
        """Format a BQ result list as a readable bullet list for the prompt."""
        if not rows:
            return "(No records found.)"
        lines = []
        for row in rows:
            parts = [f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip()]
            lines.append("- " + "  |  ".join(parts))
        text = "\n".join(lines)
        if len(text) > char_limit:
            return text[:char_limit] + "\n... [truncated to context budget]"
        return text

    # ------------------------------------------------------------------ #
    #  Fallback check when BQ has no data                                 #
    # ------------------------------------------------------------------ #

    def _no_data_check(self, source_label: str, country: str) -> SingleCheck:
        return SingleCheck(
            mandate=f"{source_label} rules for {country}",
            observations=(
                f"No {source_label} rules found in BigQuery for {country}. "
                "Run the relevant compiler to populate the database."
            ),
            status=ComplianceStatus.WARN,
            confidence_score=50.0,
            reasoning=(
                f"The {source_label} BigQuery table is empty for {country}. "
                "This is expected if the compiler has not been run. "
                "Re-run the compliance check after the compiler populates the table."
            ),
            hitl_required=True,
        )

    # ------------------------------------------------------------------ #
    #  Targeted Batching                                                   #
    # ------------------------------------------------------------------ #

    async def _run_batched_checks(
        self,
        rule_lines: list[str],
        system_prompt: str,
        user_prompt_template: str,
        batch_size: int = RULE_BATCH_SIZE,
    ) -> list[SingleCheck]:
        """
        Split rule_lines into batches of batch_size, run one LLM call per
        batch in parallel, and merge all resulting SingleCheck objects.

        Parameters
        ----------
        rule_lines:
            Individual rule strings (one per element).  Each batch will
            contain at most batch_size of these.
        system_prompt:
            System prompt passed unchanged to every batch call.
        user_prompt_template:
            User prompt string containing the literal placeholder
            ``{batch_rules}`` which is replaced with the joined batch text
            for each call.  All other content (OCR text, metadata) should
            already be embedded in the template.
        batch_size:
            Max rules per LLM call.  Default: RULE_BATCH_SIZE (25).

        Returns
        -------
        Merged list[SingleCheck] from all batches.
        Batches that raise an exception are skipped (partial success).

        Why batching matters
        --------------------
        A checklist with 120 items passed to a single prompt produces:
          - ~12k tokens of rule context (often truncated by BQ_CONTEXT_CHAR_LIMIT)
          - LLM accuracy degrades on rules near the end of a long context window
          - "Lost in the middle" effect: rules in the centre of a long list
            receive less attention than rules at the start/end.

        Batching at 25 rules per call produces 5 parallel calls of ~2.5k tokens
        each.  Every rule gets the LLM's full attention.  The 5 calls run
        concurrently, so total latency ≈ latency of one call + small overhead.
        """
        if not rule_lines:
            return []

        batches = [
            rule_lines[i: i + batch_size]
            for i in range(0, len(rule_lines), batch_size)
        ]

        async def _one_batch(batch: list[str]) -> list[SingleCheck]:
            batch_text = "\n".join(batch)
            user_prompt = user_prompt_template.replace("{batch_rules}", batch_text)
            try:
                result = await self._invoke_structured(system_prompt, user_prompt)
                return result.checks
            except Exception:
                return []  # partial success — skip failed batch

        batch_results = await asyncio.gather(
            *[_one_batch(batch) for batch in batches]
        )
        return [check for checks in batch_results for check in checks]
