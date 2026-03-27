"""
app/core/tool_selector.py
──────────────────────────
ToolSelectorEngine — Phase 3 core.

Selects the optimal AI model(s) for a given task using a multi-criteria
weighted scoring algorithm calibrated to real-world benchmarks.

══════════════════════════════════════════════════════════════════════════════
SCORING FORMULA
══════════════════════════════════════════════════════════════════════════════

  final_score = (
      performance_score  × W_PERFORMANCE   (40%)
    + speed_score        × W_SPEED         (15%)
    + specialization     × W_SPECIALIZATION(20%)
    - cost_penalty       × W_COST          (25%)
  )

Performance is further decomposed by domain:
  • coding      → 60% HumanEval  + 40% MMLU
  • analysis    → 50% GSM8K      + 50% MMLU
  • writing     → 100% MMLU (language understanding proxy)
  • presentation→ 50% MMLU       + 50% specialization bonus
  • marketing   → 50% MMLU       + 50% specialization bonus
  • general     → 100% MMLU

Benchmark scores are sourced from public leaderboards (as of Q1 2025):
  MMLU:     Massive Multitask Language Understanding (Hendrycks et al., 2021)
  HumanEval:OpenAI code generation benchmark (Chen et al., 2021)
  GSM8K:    Grade-School Math (Cobbe et al., 2021)

══════════════════════════════════════════════════════════════════════════════
COST FILTER
══════════════════════════════════════════════════════════════════════════════

  Tier.FREE  → models with $0 input + output cost (API or free-tier)
  Tier.PAID  → all models (no filter)
  Tier.ALL   → same as PAID (default)

══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from app.utils.logger import get_logger

logger = get_logger(__name__)


# ── Enums ──────────────────────────────────────────────────────────────────────

class CostTier(str, Enum):
    FREE = "free"    # Zero-cost models only
    PAID = "paid"    # Paid models only
    ALL  = "all"     # No cost filter (default)


class TaskComplexity(str, Enum):
    LOW    = "low"     # Simple Q&A, short generation  → prefer fast/cheap
    MEDIUM = "medium"  # Standard tasks               → balanced tradeoff
    HIGH   = "high"    # Complex reasoning, long-form  → prefer performance


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BenchmarkScores:
    """
    Normalized benchmark scores in [0.0, 1.0].

    Sources (as of Q1 2025 public leaderboards):
      MMLU    : https://paperswithcode.com/sota/multi-task-language-understanding-on-mmlu
      HumanEval: https://paperswithcode.com/sota/code-generation-on-humaneval
      GSM8K   : https://paperswithcode.com/sota/arithmetic-reasoning-on-gsm8k
    """
    mmlu: float       # General knowledge & reasoning
    human_eval: float # Code generation accuracy
    gsm8k: float      # Mathematical / multi-step reasoning


@dataclass(frozen=True)
class ModelCostProfile:
    """
    Pricing in USD per 1 000 tokens (as of Q1 2025 public pricing pages).
    Set to 0.0 for free-tier or open-weight models.
    """
    input_per_1k_tokens: float
    output_per_1k_tokens: float
    is_free_tier: bool = False

    @property
    def blended_cost(self) -> float:
        """Blended rate assuming ~30% input / 70% output token split."""
        return self.input_per_1k_tokens * 0.30 + self.output_per_1k_tokens * 0.70


@dataclass(frozen=True)
class ModelProfile:
    """
    Complete profile for a single AI model.

    specialization_domains: domains where this model has demonstrated
    above-average performance beyond what benchmarks capture
    (e.g. Claude's known strength in long-document reasoning).
    """
    model_id: str
    display_name: str
    provider: str                          # "openai" | "anthropic" | "google"
    benchmarks: BenchmarkScores
    cost: ModelCostProfile
    context_window_k: int                  # Max context in thousands of tokens
    avg_tokens_per_second: float           # Typical output speed
    specialization_domains: List[str] = field(default_factory=list)
    supports_vision: bool = False
    supports_function_calling: bool = True
    notes: str = ""


@dataclass
class ScoredModel:
    """Output record: a ranked model with its score breakdown and rationale."""
    rank: int
    model: ModelProfile
    final_score: float
    score_breakdown: Dict[str, float]      # component → contribution
    selection_reasons: List[str]
    warnings: List[str] = field(default_factory=list)


# ── Model Registry ─────────────────────────────────────────────────────────────
# All benchmark scores are normalized to [0, 1].
# Pricing sources: OpenAI / Anthropic / Google pricing pages (Q1 2025).

MODEL_REGISTRY: Dict[str, ModelProfile] = {

    # ── OpenAI ────────────────────────────────────────────────────────────────

    "gpt-4o": ModelProfile(
        model_id="gpt-4o",
        display_name="GPT-4o",
        provider="openai",
        benchmarks=BenchmarkScores(mmlu=0.887, human_eval=0.902, gsm8k=0.952),
        cost=ModelCostProfile(input_per_1k_tokens=0.005, output_per_1k_tokens=0.015),
        context_window_k=128,
        avg_tokens_per_second=68.0,
        specialization_domains=["coding", "analysis", "general"],
        supports_vision=True,
        notes="Best all-rounder. Strong at function calling and structured output.",
    ),
    "gpt-4o-mini": ModelProfile(
        model_id="gpt-4o-mini",
        display_name="GPT-4o Mini",
        provider="openai",
        benchmarks=BenchmarkScores(mmlu=0.820, human_eval=0.872, gsm8k=0.870),
        cost=ModelCostProfile(input_per_1k_tokens=0.00015, output_per_1k_tokens=0.0006),
        context_window_k=128,
        avg_tokens_per_second=110.0,
        specialization_domains=["coding", "general"],
        supports_vision=True,
        notes="Extremely cost-efficient. Best for high-volume, lower-complexity tasks.",
    ),
    "o1-preview": ModelProfile(
        model_id="o1-preview",
        display_name="o1 Preview",
        provider="openai",
        benchmarks=BenchmarkScores(mmlu=0.922, human_eval=0.921, gsm8k=0.978),
        cost=ModelCostProfile(input_per_1k_tokens=0.015, output_per_1k_tokens=0.060),
        context_window_k=128,
        avg_tokens_per_second=18.0,  # Slow — extended thinking
        specialization_domains=["analysis", "coding"],
        supports_vision=False,
        notes="Top reasoning model. Slow and expensive — reserve for complex analysis.",
    ),

    # ── Anthropic ─────────────────────────────────────────────────────────────

    "claude-3-5-sonnet": ModelProfile(
        model_id="claude-3-5-sonnet-20241022",
        display_name="Claude 3.5 Sonnet",
        provider="anthropic",
        benchmarks=BenchmarkScores(mmlu=0.889, human_eval=0.920, gsm8k=0.962),
        cost=ModelCostProfile(input_per_1k_tokens=0.003, output_per_1k_tokens=0.015),
        context_window_k=200,
        avg_tokens_per_second=72.0,
        specialization_domains=["writing", "coding", "presentation", "analysis"],
        supports_vision=True,
        notes="Best for long-document tasks and nuanced writing. 200K context is industry-leading.",
    ),
    "claude-3-5-haiku": ModelProfile(
        model_id="claude-3-5-haiku-20241022",
        display_name="Claude 3.5 Haiku",
        provider="anthropic",
        benchmarks=BenchmarkScores(mmlu=0.808, human_eval=0.880, gsm8k=0.882),
        cost=ModelCostProfile(input_per_1k_tokens=0.0008, output_per_1k_tokens=0.004),
        context_window_k=200,
        avg_tokens_per_second=95.0,
        specialization_domains=["writing", "general"],
        notes="Fast and affordable Anthropic model. Excellent for mid-complexity tasks.",
    ),
    "claude-3-opus": ModelProfile(
        model_id="claude-3-opus-20240229",
        display_name="Claude 3 Opus",
        provider="anthropic",
        benchmarks=BenchmarkScores(mmlu=0.868, human_eval=0.848, gsm8k=0.950),
        cost=ModelCostProfile(input_per_1k_tokens=0.015, output_per_1k_tokens=0.075),
        context_window_k=200,
        avg_tokens_per_second=25.0,
        specialization_domains=["writing", "analysis", "marketing"],
        notes="Highest-quality Anthropic writing. High cost limits use to premium tasks.",
    ),

    # ── Google ────────────────────────────────────────────────────────────────

    "gemini-1-5-pro": ModelProfile(
        model_id="gemini-1.5-pro-002",
        display_name="Gemini 1.5 Pro",
        provider="google",
        benchmarks=BenchmarkScores(mmlu=0.859, human_eval=0.841, gsm8k=0.907),
        cost=ModelCostProfile(input_per_1k_tokens=0.00125, output_per_1k_tokens=0.005),
        context_window_k=2000,  # 2M token context window
        avg_tokens_per_second=55.0,
        specialization_domains=["analysis", "presentation", "general"],
        supports_vision=True,
        notes="Massive 2M-token context. Best for tasks requiring extensive document ingestion.",
    ),
    "gemini-1-5-flash": ModelProfile(
        model_id="gemini-1.5-flash-002",
        display_name="Gemini 1.5 Flash",
        provider="google",
        benchmarks=BenchmarkScores(mmlu=0.788, human_eval=0.741, gsm8k=0.862),
        cost=ModelCostProfile(input_per_1k_tokens=0.000075, output_per_1k_tokens=0.0003),
        context_window_k=1000,
        avg_tokens_per_second=150.0,
        specialization_domains=["general"],
        supports_vision=True,
        notes="Fastest model in the registry. Ideal for real-time, latency-sensitive pipelines.",
    ),
    "gemini-2-0-flash-free": ModelProfile(
        model_id="gemini-2.0-flash-exp",
        display_name="Gemini 2.0 Flash (Free Tier)",
        provider="google",
        benchmarks=BenchmarkScores(mmlu=0.815, human_eval=0.780, gsm8k=0.882),
        cost=ModelCostProfile(
            input_per_1k_tokens=0.0,
            output_per_1k_tokens=0.0,
            is_free_tier=True,
        ),
        context_window_k=1000,
        avg_tokens_per_second=120.0,
        specialization_domains=["general"],
        supports_vision=True,
        notes="Free-tier model via Google AI Studio. Rate-limited; not for production scale.",
    ),
}


# ── Scoring weights ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ScoringWeights:
    performance: float    = 0.40
    cost: float           = 0.25
    speed: float          = 0.15
    specialization: float = 0.20

    def __post_init__(self) -> None:
        total = self.performance + self.cost + self.speed + self.specialization
        if not (0.999 < total < 1.001):
            raise ValueError(f"ScoringWeights must sum to 1.0, got {total}")


DEFAULT_WEIGHTS = ScoringWeights()


# ── Domain benchmark weights ───────────────────────────────────────────────────
# Determines how MMLU / HumanEval / GSM8K are blended for the performance score.
# Weights per domain sum to 1.0.

DOMAIN_BENCHMARK_WEIGHTS: Dict[str, Dict[str, float]] = {
    "coding":        {"mmlu": 0.40, "human_eval": 0.60, "gsm8k": 0.00},
    "analysis":      {"mmlu": 0.50, "human_eval": 0.00, "gsm8k": 0.50},
    "writing":       {"mmlu": 1.00, "human_eval": 0.00, "gsm8k": 0.00},
    "presentation":  {"mmlu": 0.70, "human_eval": 0.00, "gsm8k": 0.30},
    "marketing":     {"mmlu": 0.80, "human_eval": 0.00, "gsm8k": 0.20},
    "general":       {"mmlu": 1.00, "human_eval": 0.00, "gsm8k": 0.00},
}

# Max observed token/s across the registry (used for normalization)
_MAX_SPEED: float = max(m.avg_tokens_per_second for m in MODEL_REGISTRY.values())

# Max blended cost (used to invert cost into a "value" score)
_MAX_COST: float = max(m.cost.blended_cost for m in MODEL_REGISTRY.values()) or 1.0


# ── Engine ─────────────────────────────────────────────────────────────────────

class ToolSelectorEngine:
    """
    Selects the best-fit AI model(s) for a classified task.

    Args:
        weights:         ScoringWeights dataclass (defaults to 40/25/15/20 split).
        top_k:           Number of models to return (default 3).
        custom_registry: Override MODEL_REGISTRY (useful in tests).
    """

    def __init__(
        self,
        weights: ScoringWeights = DEFAULT_WEIGHTS,
        top_k: int = 3,
        custom_registry: Optional[Dict[str, ModelProfile]] = None,
    ) -> None:
        self.weights = weights
        self.top_k = top_k
        self.registry = custom_registry or MODEL_REGISTRY

    # ── Public interface ──────────────────────────────────────────────────────

    async def select(
        self,
        domain: str,
        cost_tier: CostTier = CostTier.ALL,
        complexity: TaskComplexity = TaskComplexity.MEDIUM,
        required_context_k: Optional[int] = None,
        requires_vision: bool = False,
        session_available_providers: Optional[List[str]] = None,
    ) -> List[ScoredModel]:
        """
        Rank and return the top-k models for a given domain and constraints.

        Args:
            domain:                      Classified domain (e.g. "coding").
            cost_tier:                   CostTier.FREE / PAID / ALL.
            complexity:                  Task complexity level.
            required_context_k:          Minimum context window in K tokens.
            requires_vision:             If True, only vision-capable models qualify.
            session_available_providers: If set, restrict to these providers
                                         (only providers the user has API keys for).

        Returns:
            List of ScoredModel sorted by descending final_score, length <= top_k.

        Raises:
            ValueError: If no models survive the filters.
        """
        await asyncio.sleep(0)  # non-blocking coroutine

        logger.info(
            "Tool selection started",
            domain=domain,
            cost_tier=cost_tier.value,
            complexity=complexity.value,
            required_context_k=required_context_k,
            requires_vision=requires_vision,
        )

        # 1. Apply hard filters
        candidates = self._apply_filters(
            domain=domain,
            cost_tier=cost_tier,
            required_context_k=required_context_k,
            requires_vision=requires_vision,
            available_providers=session_available_providers,
        )

        if not candidates:
            raise ValueError(
                f"No models match the given constraints "
                f"(domain={domain}, cost_tier={cost_tier.value}, "
                f"context_k={required_context_k}, vision={requires_vision})."
            )

        # 2. Score each candidate
        scored = [
            self._score_model(model, domain, complexity)
            for model in candidates
        ]

        # 3. Sort descending by final_score
        scored.sort(key=lambda s: s.final_score, reverse=True)

        # 4. Assign ranks and trim to top_k
        results: List[ScoredModel] = []
        for rank, scored_model in enumerate(scored[: self.top_k], start=1):
            scored_model.rank = rank
            results.append(scored_model)

        logger.info(
            "Tool selection complete",
            top_model=results[0].model.display_name,
            top_score=results[0].final_score,
            candidates_evaluated=len(scored),
        )
        return results

    # ── Filtering ─────────────────────────────────────────────────────────────

    def _apply_filters(
        self,
        domain: str,
        cost_tier: CostTier,
        required_context_k: Optional[int],
        requires_vision: bool,
        available_providers: Optional[List[str]],
    ) -> List[ModelProfile]:
        """
        Apply hard constraints to the registry and return qualifying models.

        Filters (applied in order, cheapest first for early exit):
          1. Provider availability (if session keys restrict providers).
          2. Vision capability.
          3. Context window size.
          4. Cost tier.
        """
        candidates = list(self.registry.values())

        # Filter 1: Provider availability
        if available_providers:
            normalized = [p.lower() for p in available_providers]
            candidates = [m for m in candidates if m.provider in normalized]
            logger.debug("After provider filter", remaining=len(candidates))

        # Filter 2: Vision requirement
        if requires_vision:
            candidates = [m for m in candidates if m.supports_vision]

        # Filter 3: Context window
        if required_context_k:
            candidates = [m for m in candidates if m.context_window_k >= required_context_k]

        # Filter 4: Cost tier
        if cost_tier == CostTier.FREE:
            candidates = [m for m in candidates if m.cost.is_free_tier]
        elif cost_tier == CostTier.PAID:
            candidates = [m for m in candidates if not m.cost.is_free_tier]
        # CostTier.ALL: no filter

        return candidates

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _score_model(
        self,
        model: ModelProfile,
        domain: str,
        complexity: TaskComplexity,
    ) -> ScoredModel:
        """
        Compute the weighted composite score for a single model.

        Component breakdowns:
          performance_score  : Benchmark-weighted accuracy, domain-calibrated.
          speed_score        : Normalized tokens/s relative to fastest model.
          specialization_score: Binary bonus (1.0) if domain in model's specializations.
          cost_score         : Inverted blended cost — cheaper models score higher.

        Complexity modifiers:
          HIGH  → performance weight +0.10, cost weight -0.10
          LOW   → speed weight +0.10, cost weight +0.05, performance -0.15
          MEDIUM→ use default weights unchanged
        """
        weights = self._adjust_weights_for_complexity(complexity)

        perf   = self._compute_performance_score(model, domain)
        speed  = self._compute_speed_score(model)
        spec   = self._compute_specialization_score(model, domain)
        cost   = self._compute_cost_score(model)

        final = (
            perf  * weights.performance
            + speed * weights.speed
            + spec  * weights.specialization
            + cost  * weights.cost
        )

        reasons = self._build_reasons(model, domain, perf, speed, spec, cost)
        warnings = self._build_warnings(model, domain)

        return ScoredModel(
            rank=0,  # assigned after sorting
            model=model,
            final_score=round(final, 4),
            score_breakdown={
                "performance":    round(perf * weights.performance, 4),
                "speed":          round(speed * weights.speed, 4),
                "specialization": round(spec * weights.specialization, 4),
                "cost_value":     round(cost * weights.cost, 4),
                "raw_perf":       round(perf, 4),
                "raw_speed":      round(speed, 4),
                "raw_spec":       round(spec, 4),
                "raw_cost_value": round(cost, 4),
            },
            selection_reasons=reasons,
            warnings=warnings,
        )

    def _adjust_weights_for_complexity(
        self, complexity: TaskComplexity
    ) -> ScoringWeights:
        """
        Shift scoring weights based on task complexity.

        HIGH   → reward accuracy, penalize cost less
        LOW    → reward speed and economy
        MEDIUM → use defaults unchanged
        """
        p = self.weights.performance
        c = self.weights.cost
        s = self.weights.speed
        sp = self.weights.specialization

        if complexity == TaskComplexity.HIGH:
            p, c, s, sp = 0.50, 0.15, 0.10, 0.25
        elif complexity == TaskComplexity.LOW:
            p, c, s, sp = 0.25, 0.30, 0.25, 0.20

        return ScoringWeights(performance=p, cost=c, speed=s, specialization=sp)

    def _compute_performance_score(
        self, model: ModelProfile, domain: str
    ) -> float:
        """
        Blend MMLU, HumanEval, and GSM8K scores using domain-specific weights.
        Falls back to MMLU-only for unknown domains.
        """
        bw = DOMAIN_BENCHMARK_WEIGHTS.get(domain, {"mmlu": 1.0, "human_eval": 0.0, "gsm8k": 0.0})
        score = (
            model.benchmarks.mmlu       * bw["mmlu"]
            + model.benchmarks.human_eval * bw["human_eval"]
            + model.benchmarks.gsm8k      * bw["gsm8k"]
        )
        return round(score, 4)

    def _compute_speed_score(self, model: ModelProfile) -> float:
        """Normalize tokens/s relative to the fastest model in the registry."""
        return round(model.avg_tokens_per_second / _MAX_SPEED, 4)

    def _compute_specialization_score(
        self, model: ModelProfile, domain: str
    ) -> float:
        """
        1.0 if this domain is in the model's specialization list,
        0.5 if a related domain matches,
        0.0 otherwise.
        """
        if domain in model.specialization_domains:
            return 1.0
        # Partial credit for general-purpose models or related domains
        if "general" in model.specialization_domains:
            return 0.5
        return 0.0

    def _compute_cost_score(self, model: ModelProfile) -> float:
        """
        Inverted cost score: 1.0 = free, 0.0 = most expensive in registry.
        Free-tier models always score 1.0 on cost.
        """
        if model.cost.is_free_tier:
            return 1.0
        # Invert: lower cost → higher score
        return round(1.0 - (model.cost.blended_cost / _MAX_COST), 4)

    # ── Explanation generation ────────────────────────────────────────────────

    def _build_reasons(
        self,
        model: ModelProfile,
        domain: str,
        perf: float,
        speed: float,
        spec: float,
        cost: float,
    ) -> List[str]:
        """Generate human-readable reasons for why this model was selected."""
        reasons: List[str] = []

        # Performance reason with benchmark callout
        bw = DOMAIN_BENCHMARK_WEIGHTS.get(domain, {"mmlu": 1.0, "human_eval": 0.0, "gsm8k": 0.0})
        dominant_bench = max(bw, key=lambda k: bw[k])
        bench_map = {
            "mmlu": f"MMLU {model.benchmarks.mmlu:.1%}",
            "human_eval": f"HumanEval {model.benchmarks.human_eval:.1%}",
            "gsm8k": f"GSM8K {model.benchmarks.gsm8k:.1%}",
        }
        reasons.append(
            f"Performance score {perf:.2f} — {bench_bench(dominant_bench, bench_map)} "
            f"(domain: {domain})"
        )

        # Specialization reason
        if spec == 1.0:
            reasons.append(
                f"Specializes in '{domain}' — tuned for this task type."
            )
        elif spec == 0.5:
            reasons.append("General-purpose model; no domain-specific tuning penalty.")

        # Speed reason
        tps = model.avg_tokens_per_second
        if tps >= 100:
            reasons.append(f"Very fast: ~{tps:.0f} tokens/s — ideal for real-time responses.")
        elif tps >= 50:
            reasons.append(f"Solid speed: ~{tps:.0f} tokens/s.")

        # Context window
        if model.context_window_k >= 200:
            reasons.append(
                f"Large context window ({model.context_window_k}K tokens) — handles long documents."
            )

        # Cost reason
        if model.cost.is_free_tier:
            reasons.append("Zero cost — free-tier model (rate limits apply).")
        elif model.cost.blended_cost < 0.005:
            reasons.append(
                f"Very affordable (blended ~${model.cost.blended_cost:.4f}/1K tokens)."
            )
        elif model.cost.blended_cost > 0.03:
            reasons.append(
                f"Premium pricing (${model.cost.blended_cost:.4f}/1K tokens) — justified by top-tier accuracy."
            )

        # Model notes
        if model.notes:
            reasons.append(model.notes)

        return reasons

    def _build_warnings(
        self, model: ModelProfile, domain: str
    ) -> List[str]:
        """Flag known limitations or caveats for this model/domain combination."""
        warnings: List[str] = []

        if model.cost.is_free_tier:
            warnings.append("Free-tier: subject to rate limits and may not be available for production workloads.")

        if model.avg_tokens_per_second < 25:
            warnings.append(
                f"Slow generation (~{model.avg_tokens_per_second:.0f} tokens/s) — "
                "consider o1 Preview only for batch or async tasks."
            )

        if domain == "coding" and model.benchmarks.human_eval < 0.80:
            warnings.append(
                f"HumanEval score {model.benchmarks.human_eval:.1%} is below the 80% threshold "
                "— verify generated code before use."
            )

        if not model.supports_function_calling:
            warnings.append("Does not support function calling / tool use.")

        return warnings


def bench_bench(key: str, bench_map: Dict[str, str]) -> str:
    """Helper — returns the formatted benchmark string for the dominant metric."""
    return bench_map.get(key, "")


# ── Convenience function ──────────────────────────────────────────────────────

async def select_tools(
    domain: str,
    cost_tier: CostTier = CostTier.ALL,
    complexity: TaskComplexity = TaskComplexity.MEDIUM,
    required_context_k: Optional[int] = None,
    requires_vision: bool = False,
    available_providers: Optional[List[str]] = None,
    top_k: int = 3,
) -> List[ScoredModel]:
    """
    Module-level convenience wrapper around ToolSelectorEngine.select().

    Usage:
        from app.core.tool_selector import select_tools, CostTier, TaskComplexity

        results = await select_tools(
            domain="coding",
            cost_tier=CostTier.ALL,
            complexity=TaskComplexity.HIGH,
        )
        for r in results:
            print(r.rank, r.model.display_name, r.final_score, r.selection_reasons)
    """
    engine = ToolSelectorEngine(top_k=top_k)
    return await engine.select(
        domain=domain,
        cost_tier=cost_tier,
        complexity=complexity,
        required_context_k=required_context_k,
        requires_vision=requires_vision,
        session_available_providers=available_providers,
    )