"""
app/core/intent_engine.py
──────────────────────────
IntentEngine — the core "understanding" layer of the orchestrator.

Responsibilities:
  1. Parse the user's raw request into a structured IntentAnalysisResult.
  2. Detect ambiguity via a confidence score and flag it with is_clear=False.
  3. Generate targeted ClarificationQuestion objects for the UI to render.
  4. Accept a `previous_answers` dict from prior clarification rounds and
     fold that context into a new analysis attempt (iterative refinement).

Clarification Loop contract:
  ┌─────────────────────────────────────────────────────────────────┐
  │  Round 1: user_input only         → confidence 0.65 → ask Q    │
  │  Round 2: user_input + answers    → confidence 0.92 → proceed   │
  └─────────────────────────────────────────────────────────────────┘

The engine never raises on low confidence — it always returns a result.
The caller (endpoint / orchestrator) decides whether to loop or proceed.
"""

from __future__ import annotations

import asyncio
import re
from typing import Dict, List, Optional

from app.core.key_manager import AIProvider, APIKeyManager
from app.models.analysis import ClarificationQuestion, IntentAnalysisResult
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ── Confidence threshold ──────────────────────────────────────────────────────
# Intent is considered "clear" only at or above this level.
# Value informed by retrieval-augmented QA literature (RAG precision thresholds).
_DEFAULT_CONFIDENCE_THRESHOLD = 0.90

# ── Clarification question library ───────────────────────────────────────────
# These cover the most common ambiguity dimensions across all domains.
# The engine selects a relevant subset based on detected missing_context.
_QUESTION_LIBRARY: Dict[str, ClarificationQuestion] = {
    "q_audience": ClarificationQuestion(
        id="q_audience",
        question_text="Who is the primary target audience?",
        options=["Beginners / General Public", "Domain Experts", "Investors / Executives", "Students"],
        allows_custom_input=True,
    ),
    "q_tone": ClarificationQuestion(
        id="q_tone",
        question_text="What tone should the output adopt?",
        options=["Formal / Professional", "Casual / Conversational", "Persuasive / Sales-driven", "Educational / Instructional"],
        allows_custom_input=True,
    ),
    "q_length": ClarificationQuestion(
        id="q_length",
        question_text="What is the expected output length or scope?",
        options=["Concise (< 5 items / slides)", "Medium (5–15 items / slides)", "Comprehensive (15+)", "No preference"],
        allows_custom_input=False,
    ),
    "q_format": ClarificationQuestion(
        id="q_format",
        question_text="What output format do you need?",
        options=["Structured text / bullet points", "Full prose / narrative", "Code with explanations", "Visual layout description"],
        allows_custom_input=True,
    ),
    "q_goal": ClarificationQuestion(
        id="q_goal",
        question_text="What is the primary success metric for this output?",
        options=["Clarity of explanation", "Persuasiveness / conversion", "Technical accuracy", "Creative impact"],
        allows_custom_input=True,
    ),
    "q_context": ClarificationQuestion(
        id="q_context",
        question_text="Is there additional context we should know about?",
        options=["This is for a real client / deadline", "This is a personal project", "This is experimental / research", "Confidential / NDA applies"],
        allows_custom_input=True,
    ),
}

# Maps ambiguity signals to which questions are most relevant.
_CONTEXT_TO_QUESTION_MAP: Dict[str, List[str]] = {
    "target audience":   ["q_audience"],
    "audience":          ["q_audience"],
    "tone":              ["q_tone"],
    "length":            ["q_length"],
    "scope":             ["q_length"],
    "format":            ["q_format"],
    "output format":     ["q_format"],
    "goal":              ["q_goal"],
    "objective":         ["q_goal"],
    "context":           ["q_context"],
    "background":        ["q_context"],
}


class IntentEngine:
    """
    Analyzes and structures the user's intent.

    Args:
        key_manager:          Shared APIKeyManager (from Phase 1).
        confidence_threshold: Float in [0, 1]. Default 0.90.
        use_mock:             Uses deterministic mock when True (Phase 2 default).
    """

    def __init__(
        self,
        key_manager: APIKeyManager,
        confidence_threshold: float = _DEFAULT_CONFIDENCE_THRESHOLD,
        use_mock: bool = True,
    ) -> None:
        self.key_manager = key_manager
        self.confidence_threshold = confidence_threshold
        self.use_mock = use_mock

    # ── Public interface ──────────────────────────────────────────────────────

    async def analyze_intent(
        self,
        user_input: str,
        session_id: Optional[str] = None,
        preferred_provider: AIProvider = AIProvider.OPENAI,
        previous_answers: Optional[Dict[str, str]] = None,
        domain_hint: Optional[str] = None,
    ) -> IntentAnalysisResult:
        """
        Analyze the user's intent, optionally enriched with previous answers
        from a clarification round.

        Args:
            user_input:         Raw user request (first or latest message).
            session_id:         For API key resolution.
            preferred_provider: Which AI provider to use for live analysis.
            previous_answers:   Dict of {question_id: user_answer} from prior rounds.
            domain_hint:        Domain already classified (skips re-classification).

        Returns:
            IntentAnalysisResult — caller checks `is_clear` to decide next step.
        """
        logger.info(
            "Analyzing intent",
            input_words=len(user_input.split()),
            has_previous_answers=bool(previous_answers),
            domain_hint=domain_hint,
            mode="mock" if self.use_mock else "live",
        )

        if self.use_mock:
            result = await self._mock_analyze(user_input, previous_answers)
        else:
            api_key = self.key_manager.get_key(session_id, preferred_provider)
            if not api_key:
                raise ValueError(
                    f"No API key for provider '{preferred_provider.value}'. "
                    "Register one via POST /api/v1/keys."
                )
            result = await self._live_analyze(
                user_input, api_key, preferred_provider, previous_answers, domain_hint
            )

        # ── Threshold evaluation ──────────────────────────────────────────────
        # This is always applied here regardless of mock vs live, so the
        # threshold is the single place that drives the clarification decision.
        if result.confidence_score >= self.confidence_threshold:
            result.is_clear = True
            result.clarification_questions = []
        else:
            result.is_clear = False
            if not result.clarification_questions:
                # Engine returned no questions — generate from missing_context.
                result.clarification_questions = self._generate_questions(
                    result.missing_context
                )

        logger.info(
            "Intent analysis complete",
            is_clear=result.is_clear,
            confidence=result.confidence_score,
            questions_count=len(result.clarification_questions),
        )
        return result

    # ── Mock analyzer (Phase 2) ───────────────────────────────────────────────

    async def _mock_analyze(
        self,
        user_input: str,
        previous_answers: Optional[Dict[str, str]],
    ) -> IntentAnalysisResult:
        """
        Deterministic mock that simulates the confidence boost from
        clarification rounds.

        Scoring heuristics (each adds to base confidence):
          • Word count ≥ 10         → +0.15 (sufficient detail)
          • Contains a named target → +0.10 (e.g. "for investors")
          • previous_answers given  → +0.20 per answer (context enriched)
          • Contains action verb    → +0.05
        """
        await asyncio.sleep(0.08)  # realistic async delay

        words = user_input.split()
        word_count = len(words)
        lowered = user_input.lower()

        # Base confidence from raw input richness
        confidence = 0.50

        if word_count >= 10:
            confidence += 0.15
        elif word_count >= 5:
            confidence += 0.08

        if any(kw in lowered for kw in ["for", "about", "targeting", "focused on", "regarding"]):
            confidence += 0.10

        action_verbs = ["create", "build", "write", "design", "generate", "analyze", "explain", "summarize"]
        if any(v in lowered for v in action_verbs):
            confidence += 0.05

        # Each previous answer closes a context gap (+0.12 each, capped)
        if previous_answers:
            confidence += min(len(previous_answers) * 0.12, 0.24)

        confidence = round(min(confidence, 0.99), 2)

        # Identify missing context dimensions
        missing: List[str] = []
        if not any(kw in lowered for kw in ["beginner", "expert", "investor", "student", "audience", "for"]):
            missing.append("target audience")
        if not any(kw in lowered for kw in ["formal", "casual", "professional", "friendly", "tone"]):
            missing.append("tone")
        if word_count < 8 and not previous_answers:
            missing.append("scope and objective")

        # Derive hypotheses when confidence is low
        hypotheses: List[str] = []
        if confidence < self.confidence_threshold:
            hypotheses = self._generate_hypotheses(lowered)

        return IntentAnalysisResult(
            is_clear=confidence >= self.confidence_threshold,  # will be re-evaluated above
            confidence_score=confidence,
            core_intent=self._extract_core_intent(user_input, previous_answers),
            hypotheses=hypotheses,
            missing_context=missing,
            clarification_questions=(
                self._generate_questions(missing) if confidence < self.confidence_threshold else []
            ),
        )

    def _extract_core_intent(
        self,
        user_input: str,
        previous_answers: Optional[Dict[str, str]],
    ) -> str:
        """Compose a one-line intent summary from input + any resolved answers."""
        intent = user_input.strip().rstrip(".")
        if previous_answers:
            addenda = []
            if "q_audience" in previous_answers:
                addenda.append(f"targeting {previous_answers['q_audience']}")
            if "q_tone" in previous_answers:
                addenda.append(f"in a {previous_answers['q_tone'].lower()} tone")
            if "q_length" in previous_answers:
                addenda.append(f"with scope: {previous_answers['q_length'].lower()}")
            if addenda:
                intent = f"{intent}, {', '.join(addenda)}"
        return intent

    def _generate_hypotheses(self, lowered_input: str) -> List[str]:
        """Generate plausible alternative interpretations for ambiguous inputs."""
        hypotheses = []
        if "presentation" in lowered_input or "slide" in lowered_input:
            hypotheses = [
                "User wants a complete slide deck with speaker notes",
                "User wants only the slide outline / structure",
                "User wants design recommendations without written content",
            ]
        elif "code" in lowered_input or "script" in lowered_input:
            hypotheses = [
                "User wants a working implementation from scratch",
                "User wants pseudocode / high-level design",
                "User wants a code review of existing work",
            ]
        else:
            hypotheses = [
                "User wants a structured document",
                "User wants a quick summary / outline",
            ]
        return hypotheses[:3]

    def _generate_questions(
        self, missing_context: List[str]
    ) -> List[ClarificationQuestion]:
        """
        Map each missing_context item to a question from the library.
        Returns at most 3 questions to avoid overwhelming the user.
        """
        question_ids: List[str] = []
        for context_item in missing_context:
            context_lower = context_item.lower()
            for signal, q_ids in _CONTEXT_TO_QUESTION_MAP.items():
                if signal in context_lower:
                    for qid in q_ids:
                        if qid not in question_ids:
                            question_ids.append(qid)

        # Always include q_audience as a fallback if nothing matched
        if not question_ids:
            question_ids = ["q_audience", "q_tone"]

        return [
            _QUESTION_LIBRARY[qid]
            for qid in question_ids[:3]  # max 3 questions per round
            if qid in _QUESTION_LIBRARY
        ]

    # ── Live analyzer (Phase 4) ───────────────────────────────────────────────

    async def _live_analyze(
        self,
        user_input: str,
        api_key: str,
        provider: AIProvider,
        previous_answers: Optional[Dict[str, str]],
        domain_hint: Optional[str],
    ) -> IntentAnalysisResult:
        """
        Calls a real LLM with a structured output schema.

        System prompt uses XML-tagged sections to separate:
          <task>       — what the engine must do
          <schema>     — exact JSON fields and types expected
          <examples>   — few-shot demonstrations
          <constraints>— hard rules (no hallucination, no markdown)

        Response is parsed directly into IntentAnalysisResult by Pydantic.
        Implemented in Phase 4.
        """
        raise NotImplementedError(
            "_live_analyze is implemented in Phase 4 (provider integration layer)."
        )