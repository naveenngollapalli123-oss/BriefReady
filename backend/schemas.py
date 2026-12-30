"""Pydantic schemas for request validation, Gemini structured output, and API responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

PriorityLevel = Literal["high", "medium", "low"]
ClarityLevel = Literal["low", "medium", "high"]
DeliverableStatus = Literal["confirmed", "to_be_confirmed"]

TO_BE_CONFIRMED = "To be confirmed"


# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------

class AnalyseRequest(BaseModel):
    project_request: str = Field(
        ...,
        description="Raw client project request pasted by the freelancer.",
    )

    @field_validator("project_request")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Please paste a client project request before analysing.")
        if len(cleaned) > 20_000:
            raise ValueError(
                "The project request is too long (maximum 20,000 characters). "
                "Please trim it and try again."
            )
        return cleaned


# ---------------------------------------------------------------------------
# Gemini structured output schemas (sent as `response_schema`)
# ---------------------------------------------------------------------------

class GeminiInputAssessment(BaseModel):
    is_too_short_or_vague: bool = Field(
        description=(
            "True if the request lacks enough detail to define core project scope, "
            "deliverables, audience, or constraints."
        )
    )
    clarity_score: ClarityLevel = Field(
        description="Overall clarity of the original client request: low, medium, or high."
    )
    summary: str = Field(
        description="Brief objective summary of what can and cannot be understood from the text."
    )
    cannot_be_determined: list[str] = Field(
        default_factory=list,
        description=(
            "Key things that cannot be determined from this request, especially when "
            "the request is short or vague."
        ),
    )


class GeminiConfirmedItem(BaseModel):
    requirement: str = Field(
        description="A concise statement of an explicit requirement stated by the client."
    )
    category: str = Field(
        description=(
            "Short category label such as Goal, Feature, Deliverable, Platform, "
            "Audience, Timeline, Budget, Brand, Content, or Constraint."
        )
    )
    evidence_quote: str = Field(
        description=(
            "Exact, verbatim substring copied character-for-character from the "
            "original client request that proves this requirement."
        )
    )


class GeminiUnclearItem(BaseModel):
    statement: str = Field(
        description="A concise label for the vague, subjective, or ambiguous requirement."
    )
    evidence_quote: str = Field(
        description=(
            "Exact, verbatim substring copied character-for-character from the "
            "original client request containing the vague or ambiguous statement."
        )
    )
    explanation: str = Field(
        description="Plain-language explanation of why this statement is ambiguous or open to interpretation."
    )
    clarification_needed: str = Field(
        description="The specific decision or metric needed to make this requirement concrete."
    )


class GeminiMissingItem(BaseModel):
    topic: str = Field(
        description="Short name of the missing decision (e.g., Budget, Deadline, Target Audience)."
    )
    description: str = Field(
        description="What important information is not mentioned at all in the request."
    )
    impact: str = Field(
        description="Why this missing decision matters before quoting or starting work."
    )
    priority: PriorityLevel = Field(
        description="How urgent this missing decision is: high, medium, or low."
    )


class GeminiRejectedItem(BaseModel):
    item: str = Field(
        description=(
            "A feature, scope item, or option the client explicitly excluded or rejected. "
            "Do NOT put unmentioned/missing items here."
        )
    )
    evidence_quote: str = Field(
        description=(
            "Exact, verbatim substring copied character-for-character from the "
            "original client request proving the client rejected or excluded this."
        )
    )
    notes: str = Field(
        default="",
        description="Brief clarifying note about the exclusion, if relevant.",
    )


class GeminiProjectBrief(BaseModel):
    project_title: str = Field(
        description=(
            "Short neutral title grounded in confirmed request wording, or 'To be confirmed' "
            "if no project type can be determined."
        )
    )
    overview: str = Field(
        description=(
            "Factual summary using ONLY confirmed information. Do not invent facts or assume intent. "
            "If insufficient detail exists, state 'To be confirmed'."
        )
    )
    objectives: list[str] = Field(
        default_factory=list,
        description="Confirmed objectives only. Use ['To be confirmed'] if none are explicitly stated.",
    )
    target_audience: str = Field(
        description="Confirmed target audience, or 'To be confirmed' if not clearly specified."
    )
    confirmed_scope: list[str] = Field(
        default_factory=list,
        description="Explicitly confirmed in-scope items only. Use ['To be confirmed'] if none.",
    )
    out_of_scope: list[str] = Field(
        default_factory=list,
        description=(
            "Only items explicitly rejected/excluded by the client. "
            "Use ['None explicitly stated'] if the client did not exclude anything."
        ),
    )
    deliverables_summary: list[str] = Field(
        default_factory=list,
        description="Explicitly confirmed deliverables only. Use ['To be confirmed'] if unspecified.",
    )
    timeline: str = Field(
        description="Exact confirmed timeline/deadline, or 'To be confirmed' if missing or vague."
    )
    budget: str = Field(
        description="Exact confirmed budget, or 'To be confirmed' if missing or vague."
    )
    constraints_and_preferences: list[str] = Field(
        default_factory=list,
        description=(
            "Explicit technical, brand, legal, or workflow constraints only. "
            "Use ['To be confirmed'] if none are explicitly stated."
        ),
    )
    open_items: list[str] = Field(
        default_factory=list,
        description="Short list of unresolved items requiring client confirmation.",
    )


class GeminiDeliverableItem(BaseModel):
    item: str = Field(description="Deliverable name or description.")
    status: DeliverableStatus = Field(
        description="'confirmed' ONLY if explicitly stated in the request; otherwise 'to_be_confirmed'."
    )
    evidence_quote: str = Field(
        default="",
        description="Exact verbatim quote from the request if status is 'confirmed'; empty string otherwise.",
    )
    notes: str = Field(
        default="",
        description="Clarifying note (for example, what still needs to be confirmed).",
    )


class GeminiClientQuestion(BaseModel):
    priority: PriorityLevel = Field(description="Priority: high, medium, or low.")
    topic: str = Field(description="Short topic label matching the gap or ambiguity.")
    question: str = Field(description="Clear, polite, direct question to send to the client.")
    reason: str = Field(description="Why asking this prevents scope creep, rework, or misunderstanding.")


class GeminiAnalysisPayload(BaseModel):
    """Exact JSON schema requested from Gemini."""

    input_assessment: GeminiInputAssessment
    confirmed: list[GeminiConfirmedItem] = Field(default_factory=list)
    unclear: list[GeminiUnclearItem] = Field(default_factory=list)
    missing: list[GeminiMissingItem] = Field(default_factory=list)
    explicitly_rejected: list[GeminiRejectedItem] = Field(default_factory=list)
    project_brief: GeminiProjectBrief
    deliverables_checklist: list[GeminiDeliverableItem] = Field(default_factory=list)
    client_questions: list[GeminiClientQuestion] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# API response schemas (enriched by deterministic backend validator)
# ---------------------------------------------------------------------------

class VerifiedConfirmedItem(GeminiConfirmedItem):
    quote_verified: bool = True


class VerifiedUnclearItem(GeminiUnclearItem):
    quote_verified: bool = False


class VerifiedRejectedItem(GeminiRejectedItem):
    quote_verified: bool = True


class VerifiedDeliverableItem(GeminiDeliverableItem):
    quote_verified: bool = False


class VerificationAdjustment(BaseModel):
    section: Literal["confirmed", "unclear", "explicitly_rejected", "deliverable"]
    item: str
    submitted_quote: str = ""
    action: Literal["moved_to_unclear", "quote_removed", "excluded", "downgraded_to_tbc"]
    reason: str


class QuoteVerificationStats(BaseModel):
    total_quotes_checked: int
    verified_quotes: int
    downgraded_or_removed: int
    adjustments: list[VerificationAdjustment] = Field(default_factory=list)


class AnalyseResponse(BaseModel):
    original_request: str
    model_used: str
    input_assessment: GeminiInputAssessment
    confirmed: list[VerifiedConfirmedItem]
    unclear: list[VerifiedUnclearItem]
    missing: list[GeminiMissingItem]
    explicitly_rejected: list[VerifiedRejectedItem]
    project_brief: GeminiProjectBrief
    deliverables_checklist: list[VerifiedDeliverableItem]
    client_questions: list[GeminiClientQuestion]
    validation_warnings: list[str]
    quote_verification: QuoteVerificationStats


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    app: str
    tagline: str
    ai_configured: bool
    model: str
    setup_message: str | None = None
    setup_steps: list[str] = Field(default_factory=list)
