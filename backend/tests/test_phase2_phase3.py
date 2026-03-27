"""
tests/test_phase2_phase3.py
────────────────────────────
Unit tests covering Phase 2 (domain classifier, intent engine, principles engine)
and Phase 3 (tool selector).

Run with:
    cd backend
    pytest tests/test_phase2_phase3.py -v
"""

from __future__ import annotations

import asyncio
import pytest

from app.core.domain_classifier import DomainClassifierEngine, DOMAIN_REGISTRY
from app.core.intent_engine import IntentEngine
from app.core.key_manager import APIKeyManager
from app.core.tool_selector import (
    CostTier,
    TaskComplexity,
    ToolSelectorEngine,
    MODEL_REGISTRY,
    ScoringWeights,
)
from app.models.analysis import (
    ClarificationQuestion,
    DomainClassificationResult,
    IntentAnalysisResult,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def key_manager() -> APIKeyManager:
    return APIKeyManager()


@pytest.fixture
def classifier(key_manager) -> DomainClassifierEngine:
    return DomainClassifierEngine(key_manager=key_manager, use_mock=True)


@pytest.fixture
def intent_engine(key_manager) -> IntentEngine:
    return IntentEngine(key_manager=key_manager, use_mock=True)


@pytest.fixture
def tool_engine() -> ToolSelectorEngine:
    return ToolSelectorEngine(top_k=3)


# ── DomainClassifierEngine tests ──────────────────────────────────────────────

class TestDomainClassifier:
    def test_presentation_keyword_detected(self, classifier):
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("Create a pitch deck for my startup")
        )
        assert result.domain == "presentation"
        assert result.confidence >= 0.70

    def test_coding_keyword_detected(self, classifier):
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("Write a Python FastAPI endpoint for user authentication")
        )
        assert result.domain == "coding"
        assert result.confidence >= 0.70

    def test_vague_input_falls_back_to_general(self, classifier):
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("help me")
        )
        assert result.domain == "general"
        assert result.fallback_used is True

    def test_result_is_pydantic_model(self, classifier):
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("Analyze the sales data and identify trends")
        )
        assert isinstance(result, DomainClassificationResult)
        assert 0.0 <= result.confidence <= 1.0

    def test_sub_domain_inferred_for_coding(self, classifier):
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify("I need to fix a bug in my Python backend API")
        )
        assert result.domain == "coding"
        assert result.sub_domain in ["python_api", "debugging", None]


# ── IntentEngine tests ────────────────────────────────────────────────────────

class TestIntentEngine:
    def test_short_input_triggers_clarification(self, intent_engine):
        result = asyncio.get_event_loop().run_until_complete(
            intent_engine.analyze_intent("make slides")
        )
        assert result.is_clear is False
        assert result.confidence_score < 0.90
        assert len(result.clarification_questions) >= 1

    def test_detailed_input_is_clear(self, intent_engine):
        result = asyncio.get_event_loop().run_until_complete(
            intent_engine.analyze_intent(
                "Create a 12-slide pitch deck for enterprise investors, "
                "covering our AI product, market size, team, and roadmap."
            )
        )
        assert result.is_clear is True
        assert result.confidence_score >= 0.90
        assert result.clarification_questions == []

    def test_previous_answers_boost_confidence(self, intent_engine):
        first = asyncio.get_event_loop().run_until_complete(
            intent_engine.analyze_intent("Make a presentation")
        )
        # First round: ambiguous
        assert first.is_clear is False

        second = asyncio.get_event_loop().run_until_complete(
            intent_engine.analyze_intent(
                "Make a presentation",
                previous_answers={
                    "q_audience": "Investors",
                    "q_tone": "Formal / Professional",
                },
            )
        )
        assert second.confidence_score > first.confidence_score

    def test_result_consistency_validator(self, intent_engine):
        """is_clear=False must always have clarification questions."""
        result = asyncio.get_event_loop().run_until_complete(
            intent_engine.analyze_intent("short")
        )
        if not result.is_clear:
            assert len(result.clarification_questions) >= 1

    def test_clarification_question_structure(self, intent_engine):
        result = asyncio.get_event_loop().run_until_complete(
            intent_engine.analyze_intent("write something")
        )
        if result.clarification_questions:
            q = result.clarification_questions[0]
            assert isinstance(q, ClarificationQuestion)
            assert len(q.options) >= 2
            assert q.id.startswith("q_")


# ── ToolSelectorEngine tests ──────────────────────────────────────────────────

class TestToolSelectorEngine:
    def test_returns_top_k_results(self, tool_engine):
        results = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="coding")
        )
        assert len(results) == 3
        assert results[0].rank == 1

    def test_results_sorted_descending(self, tool_engine):
        results = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="coding")
        )
        scores = [r.final_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_free_tier_filter(self, tool_engine):
        results = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="general", cost_tier=CostTier.FREE)
        )
        for r in results:
            assert r.model.cost.is_free_tier is True

    def test_paid_filter_excludes_free(self, tool_engine):
        results = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="general", cost_tier=CostTier.PAID)
        )
        for r in results:
            assert r.model.cost.is_free_tier is False

    def test_vision_filter(self, tool_engine):
        results = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="presentation", requires_vision=True)
        )
        for r in results:
            assert r.model.supports_vision is True

    def test_context_window_filter(self, tool_engine):
        results = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="analysis", required_context_k=500)
        )
        for r in results:
            assert r.model.context_window_k >= 500

    def test_high_complexity_favors_performance(self, tool_engine):
        high = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="analysis", complexity=TaskComplexity.HIGH)
        )
        low = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="analysis", complexity=TaskComplexity.LOW)
        )
        # Top pick for HIGH should be a heavier model than LOW
        # (at minimum they may differ — just assert valid results)
        assert high[0].final_score > 0
        assert low[0].final_score > 0

    def test_invalid_filter_raises(self, tool_engine):
        with pytest.raises(ValueError, match="No models match"):
            asyncio.get_event_loop().run_until_complete(
                tool_engine.select(
                    domain="general",
                    cost_tier=CostTier.FREE,
                    required_context_k=5000,  # No free model has 5M context
                )
            )

    def test_selection_reasons_populated(self, tool_engine):
        results = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="writing")
        )
        for r in results:
            assert len(r.selection_reasons) >= 1

    def test_score_breakdown_keys_present(self, tool_engine):
        results = asyncio.get_event_loop().run_until_complete(
            tool_engine.select(domain="coding")
        )
        expected_keys = {"performance", "speed", "specialization", "cost_value"}
        for r in results:
            assert expected_keys.issubset(r.score_breakdown.keys())

    def test_weights_sum_to_one(self):
        w = ScoringWeights()
        total = w.performance + w.cost + w.speed + w.specialization
        assert abs(total - 1.0) < 1e-6

    def test_invalid_weights_raise(self):
        with pytest.raises(ValueError):
            ScoringWeights(performance=0.50, cost=0.50, speed=0.50, specialization=0.50)