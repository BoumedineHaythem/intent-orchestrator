"""
app/models/analysis.py
───────────────────────
Pydantic v2 models for all analysis outputs produced by Phase 2 engines.

Design philosophy:
  • Every field has a description → auto-documented in OpenAPI schema.
  • Validators enforce domain invariants (confidence range, non-empty text)
    so the rest of the codebase never needs to re-validate these values.
  • Models are frozen=False intentionally — the intent engine updates
    `is_clear` and `clarification_questions` after threshold evaluation.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ── Clarification ─────────────────────────────────────────────────────────────

class ClarificationQuestion(BaseModel):
    """
    A single clarification question surfaced when the intent engine's confidence
    falls below the acceptance threshold.  The frontend renders each question as
    a radio-button or checkbox group, with an optional free-text fallback.
    """

    id: str = Field(
        ...,
        description="Stable identifier for this question (e.g. 'q_audience').",
        examples=["q_audience"],
    )
    question_text: str = Field(
        ...,
        min_length=5,
        description="The human-readable question displayed to the user.",
        examples=["Who is the target audience for this content?"],
    )
    options: List[str] = Field(
        ...,
        min_length=2,
        description="Multiple-choice answers rendered as radio buttons or checkboxes.",
        examples=[["Beginners", "Experts", "Investors", "General Public"]],
    )
    allows_custom_input: bool = Field(
        default=True,
        description="When True the UI shows an additional free-text field below the options.",
    )

    @field_validator("options")
    @classmethod
    def options_must_be_unique(cls, v: List[str]) -> List[str]:
        if len(v) != len(set(v)):
            raise ValueError("Clarification options must be unique strings.")
        return v


# ── Intent Analysis ───────────────────────────────────────────────────────────

class IntentAnalysisResult(BaseModel):
    """
    Structured output of the IntentEngine.

    `is_clear` is derived from `confidence_score` by the engine after
    threshold evaluation — do not set it manually from outside the engine.
    """

    is_clear: bool = Field(
        ...,
        description="True when confidence_score >= the engine's acceptance threshold (default 0.90).",
    )
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized confidence score in [0, 1].",
        examples=[0.96],
    )
    core_intent: str = Field(
        ...,
        min_length=3,
        description="The principal objective the user wants to achieve, paraphrased by the model.",
        examples=["Build a 10-slide pitch deck for a SaaS product targeting CTOs."],
    )
    hypotheses: List[str] = Field(
        default_factory=list,
        description="Alternative interpretations considered when intent is ambiguous.",
    )
    missing_context: List[str] = Field(
        default_factory=list,
        description="Specific information gaps that reduce confidence.",
        examples=[["Target audience", "Desired tone", "Slide count"]],
    )
    clarification_questions: List[ClarificationQuestion] = Field(
        default_factory=list,
        description="Questions to present to the user when is_clear is False.",
    )

    @model_validator(mode="after")
    def validate_consistency(self) -> "IntentAnalysisResult":
        """
        Ensures internal consistency:
        - Clear intents should not carry clarification questions.
        - Unclear intents must have at least one clarification question.
        """
        if self.is_clear and self.clarification_questions:
            # Engine override: strip questions when confidence is high.
            self.clarification_questions = []
        if not self.is_clear and not self.clarification_questions:
            raise ValueError(
                "is_clear=False requires at least one clarification_question."
            )
        return self


# ── Domain Classification ─────────────────────────────────────────────────────

class DomainClassificationResult(BaseModel):
    """
    Output of the DomainClassifierEngine.
    Drives which Knowledge Base file is loaded and which benchmark weights
    are applied by the ToolSelectorEngine in Phase 3.
    """

    domain: str = Field(
        ...,
        min_length=2,
        description="Top-level domain (must match a KB domain file name).",
        examples=["presentation", "coding", "marketing", "writing", "analysis"],
    )
    sub_domain: Optional[str] = Field(
        default=None,
        description="Finer-grained category within the domain.",
        examples=["pitch_deck", "python_api", "email_campaign"],
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Classification confidence in [0, 1].",
    )
    fallback_used: bool = Field(
        default=False,
        description="True when the classifier fell back to 'general' due to low confidence.",
    )

    @field_validator("domain")
    @classmethod
    def domain_lowercase(cls, v: str) -> str:
        return v.strip().lower()