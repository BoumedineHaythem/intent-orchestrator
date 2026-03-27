"""
app/core/domain_classifier.py
──────────────────────────────
DomainClassifierEngine — identifies the knowledge domain of a user's request
and routes it to the correct Knowledge Base partition.

Architecture:
  • async by design — never blocks the event loop during LLM calls.
  • Provider-agnostic — the same engine drives OpenAI, Anthropic, or Google AI
    by swapping the _provider_dispatch table.
  • Real LLM calls use structured JSON output mode (OpenAI response_format /
    Anthropic tool_use / Gemini response_schema) so the response can be
    parsed directly into DomainClassificationResult with zero regex.

Phase 2 ships with a high-fidelity mock that mirrors real LLM latency and
output structure. Replace `_mock_classify` with `_live_classify` in Phase 4
once provider integration is wired up.
"""

from __future__ import annotations

import asyncio
import re
from typing import Dict, List, Optional

from app.core.key_manager import AIProvider, APIKeyManager
from app.models.analysis import DomainClassificationResult
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ── Domain registry ───────────────────────────────────────────────────────────

# Top-level domains → associated keyword signals (used by the mock AND as a
# prompt injection for real LLMs to constrain their output vocabulary).
DOMAIN_REGISTRY: Dict[str, Dict] = {
    "presentation": {
        "description": "Slide decks, pitch decks, educational presentations, visual storytelling.",
        "keywords": ["slide", "presentation", "deck", "pitch", "powerpoint", "keynote", "visual", "lecture"],
        "sub_domains": ["pitch_deck", "educational", "product_demo", "conference_talk", "report"],
    },
    "coding": {
        "description": "Software development, debugging, architecture, code review.",
        "keywords": ["code", "api", "function", "bug", "implement", "class", "script", "database", "backend", "frontend"],
        "sub_domains": ["python_api", "frontend_ui", "database", "devops", "algorithm", "debugging"],
    },
    "marketing": {
        "description": "Copywriting, campaigns, brand messaging, SEO, social media.",
        "keywords": ["marketing", "campaign", "ad", "copy", "brand", "seo", "email", "social media", "funnel"],
        "sub_domains": ["email_campaign", "social_media", "landing_page", "ad_copy", "brand_strategy"],
    },
    "writing": {
        "description": "Long-form content, articles, essays, creative writing, documentation.",
        "keywords": ["write", "article", "essay", "story", "blog", "document", "report", "draft"],
        "sub_domains": ["blog_post", "technical_doc", "creative_fiction", "academic_essay", "report"],
    },
    "analysis": {
        "description": "Data analysis, research synthesis, comparison, evaluation.",
        "keywords": ["analyze", "compare", "evaluate", "research", "data", "trend", "insight", "study"],
        "sub_domains": ["data_analysis", "competitive_research", "literature_review", "market_study"],
    },
    "general": {
        "description": "Catch-all for requests that do not fit a specific domain.",
        "keywords": [],
        "sub_domains": [],
    },
}

_CONFIDENCE_FALLBACK_THRESHOLD = 0.55  # below this → force "general" domain


class DomainClassifierEngine:
    """
    Classifies user input into a supported knowledge domain.

    Args:
        key_manager: Shared APIKeyManager instance (from Phase 1).
        use_mock:    If True (default in Phase 2), uses keyword-based mock
                     classification instead of a live LLM call.
    """

    def __init__(
        self,
        key_manager: APIKeyManager,
        use_mock: bool = True,
    ) -> None:
        self.key_manager = key_manager
        self.use_mock = use_mock
        self.supported_domains: List[str] = list(DOMAIN_REGISTRY.keys())

    # ── Public interface ──────────────────────────────────────────────────────

    async def classify(
        self,
        user_input: str,
        session_id: Optional[str] = None,
        preferred_provider: AIProvider = AIProvider.OPENAI,
    ) -> DomainClassificationResult:
        """
        Classify user_input into a domain.

        Args:
            user_input:         Raw text from the user.
            session_id:         Used to resolve the API key for the session.
            preferred_provider: Which AI provider to use for live classification.

        Returns:
            DomainClassificationResult with domain, sub_domain, and confidence.

        Raises:
            ValueError: If a live call is requested but no API key is available.
        """
        logger.info(
            "Classifying domain",
            input_length=len(user_input),
            provider=preferred_provider.value,
            mode="mock" if self.use_mock else "live",
        )

        if self.use_mock:
            result = await self._mock_classify(user_input)
        else:
            api_key = self.key_manager.get_key(session_id, preferred_provider)
            if not api_key:
                raise ValueError(
                    f"No API key available for provider '{preferred_provider.value}'. "
                    "Set it via POST /api/v1/keys or configure the environment variable."
                )
            result = await self._live_classify(user_input, api_key, preferred_provider)

        # Force fallback if confidence is too low
        if result.confidence < _CONFIDENCE_FALLBACK_THRESHOLD:
            logger.info(
                "Low confidence — falling back to 'general' domain",
                original_domain=result.domain,
                confidence=result.confidence,
            )
            return DomainClassificationResult(
                domain="general",
                sub_domain=None,
                confidence=result.confidence,
                fallback_used=True,
            )

        logger.info(
            "Domain classified",
            domain=result.domain,
            sub_domain=result.sub_domain,
            confidence=result.confidence,
        )
        return result

    # ── Mock classifier (Phase 2) ─────────────────────────────────────────────

    async def _mock_classify(self, user_input: str) -> DomainClassificationResult:
        """
        Keyword-weighted classifier that mimics what a real LLM would return.

        Algorithm:
          1. Tokenize input to lowercase words.
          2. For each domain, count keyword hits weighted by position
             (title-position hits count 1.5x).
          3. Normalize scores → confidence probability distribution.
          4. Pick the highest-scoring domain; derive sub_domain via regex hints.

        This mock is deterministic and fast (<1 ms), making it ideal for
        unit tests and local development without burning API credits.
        """
        # Simulate realistic async latency (removed in production)
        await asyncio.sleep(0.05)

        normalized = user_input.lower()
        tokens = set(re.findall(r"\b\w+\b", normalized))

        scores: Dict[str, float] = {}
        for domain, meta in DOMAIN_REGISTRY.items():
            if domain == "general":
                scores[domain] = 0.01  # baseline, never wins unless everything else fails
                continue

            hit_count = sum(
                1.5 if kw in normalized[:50] else 1.0  # early-mention bonus
                for kw in meta["keywords"]
                if kw in tokens or kw in normalized
            )
            scores[domain] = hit_count

        best_domain = max(scores, key=lambda d: scores[d])
        best_score = scores[best_domain]

        # Derive confidence as the fraction of max possible hits
        max_keywords = max(len(DOMAIN_REGISTRY[d]["keywords"]) for d in DOMAIN_REGISTRY if d != "general")
        raw_confidence = min(best_score / max(max_keywords * 0.5, 1), 1.0)

        # No domain matched meaningfully → general fallback
        if best_score < 0.5:
            return DomainClassificationResult(
                domain="general",
                sub_domain=None,
                confidence=0.50,
                fallback_used=True,
            )

        sub_domain = self._infer_sub_domain(best_domain, normalized)

        return DomainClassificationResult(
            domain=best_domain,
            sub_domain=sub_domain,
            confidence=round(min(0.60 + raw_confidence * 0.40, 0.99), 2),
            fallback_used=False,
        )

    def _infer_sub_domain(self, domain: str, text: str) -> Optional[str]:
        """Lightweight regex-based sub-domain inference from the input text."""
        sub_domain_patterns: Dict[str, List[tuple]] = {
            "presentation": [
                (r"\bpitch\b", "pitch_deck"),
                (r"\blecture|course|class\b", "educational"),
                (r"\bproduct|demo\b", "product_demo"),
            ],
            "coding": [
                (r"\bpython|fastapi|django|flask\b", "python_api"),
                (r"\breact|next\.?js|vue|angular\b", "frontend_ui"),
                (r"\bsql|postgres|mongo|database\b", "database"),
                (r"\bbug|error|fix|debug\b", "debugging"),
            ],
            "marketing": [
                (r"\bemail|newsletter\b", "email_campaign"),
                (r"\bsocial|instagram|twitter|linkedin\b", "social_media"),
                (r"\bad|advertisement|banner\b", "ad_copy"),
            ],
            "writing": [
                (r"\bblog|post|article\b", "blog_post"),
                (r"\bdoc|documentation|readme\b", "technical_doc"),
                (r"\bstory|fiction|novel\b", "creative_fiction"),
            ],
            "analysis": [
                (r"\bdata|dataset|csv|chart\b", "data_analysis"),
                (r"\bmarket|competitor|competitive\b", "competitive_research"),
            ],
        }
        for pattern, sub in sub_domain_patterns.get(domain, []):
            if re.search(pattern, text):
                return sub
        return None

    # ── Live classifier (Phase 4) ─────────────────────────────────────────────

    async def _live_classify(
        self,
        user_input: str,
        api_key: str,
        provider: AIProvider,
    ) -> DomainClassificationResult:
        """
        Real LLM classification with structured output.

        Implemented in Phase 4.  Each provider uses its own structured output
        mechanism:
          • OpenAI  → response_format={"type": "json_object"} + system schema prompt
          • Anthropic → tool_use with input_schema matching DomainClassificationResult
          • Google AI → response_schema parameter in GenerationConfig

        The parsed JSON is validated directly by Pydantic — no regex needed.
        """
        # Phase 4 placeholder — structured prompt template is ready below.
        _system_prompt = f"""
You are a domain classification engine. Given a user's task description,
output ONLY a JSON object with these exact fields:
  domain      — one of: {', '.join(d for d in self.supported_domains if d != 'general')}
  sub_domain  — string or null
  confidence  — float in [0.0, 1.0]
  fallback_used — boolean

Domain descriptions:
{chr(10).join(f'  {d}: {m["description"]}' for d, m in DOMAIN_REGISTRY.items() if d != "general")}

Rules:
  - Output ONLY the JSON object. No explanation, no markdown.
  - confidence reflects how certain you are, not how well the user wrote.
  - Use "general" only if no domain fits with confidence >= 0.55.
"""
        raise NotImplementedError(
            "_live_classify will be implemented in Phase 4 (provider integration layer)."
        )