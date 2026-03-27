"""
app/core/principles_engine.py
──────────────────────────────
PrinciplesEngine — reads from the Knowledge Base (Phase 1) and compiles
domain principles into injectable system instructions for the Prompt Builder.

Key behaviors:
  • Uses the shared KBLoader singleton (never reads from disk after startup).
  • Supports weight filtering to select only high-importance principles.
  • Compiles rules into three output formats:
      1. system_rules      — formatted strings ready for prompt injection
      2. rule_objects      — full dicts for programmatic use / logging
      3. trigger_rules     — rules matching a specific context trigger keyword
  • Async interface (extract_system_rules is async) so it integrates cleanly
    with the async orchestrator pipeline; internally synchronous (CPU-bound).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.kb.loader import kb_loader
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class CompiledPrinciple:
    """
    A single principle compiled from the KB into an injection-ready form.

    Fields:
        principle_id:    Source principle ID (e.g. "CLT-001").
        principle_name:  Human-readable name.
        weight:          Original weight from the KB [0.0, 1.0].
        system_rule:     Formatted multi-line string ready for prompt injection.
        raw:             The original principle dict from the JSON (for debugging).
    """
    principle_id: str
    principle_name: str
    weight: float
    system_rule: str
    raw: Dict[str, Any] = field(repr=False)


class PrinciplesEngine:
    """
    Translates KB domain principles into LLM-injectable system instructions.

    Args:
        kb_base_path: Overrides the default KB path (useful for testing).
                      If None, uses the shared `kb_loader` singleton.
    """

    def __init__(self, kb_base_path: Optional[str] = None) -> None:
        # Accept an override path so tests can point at a fixture directory.
        # In production we always use the pre-loaded singleton.
        self._override_path = kb_base_path

    # ── Public async interface ────────────────────────────────────────────────

    async def extract_system_rules(
        self,
        domain: str,
        min_weight: float = 0.80,
        triggers: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Extract and format principles as system rule strings.

        Args:
            domain:     Domain name matching a KB file (e.g. "presentation").
            min_weight: Only include principles with weight >= this value.
            triggers:   Optional list of trigger keywords to additionally filter
                        individual rules within each principle (e.g. ["text_heavy"]).

        Returns:
            List of formatted rule strings, sorted by descending weight.
            Each string is ready to be inserted into a system prompt.
        """
        compiled = await self._compile_principles(domain, min_weight, triggers)
        return [p.system_rule for p in compiled]

    async def extract_compiled_principles(
        self,
        domain: str,
        min_weight: float = 0.80,
    ) -> List[CompiledPrinciple]:
        """
        Same as extract_system_rules but returns full CompiledPrinciple objects.
        Useful for the orchestrator to build rich metadata alongside the prompt.
        """
        return await self._compile_principles(domain, min_weight, None)

    async def get_prompt_injections(self, domain: str) -> List[str]:
        """
        Return only the `prompt_injection` strings from each principle — the
        compact one-liner version used in tighter token budgets.
        """
        await asyncio.sleep(0)  # yield control to the event loop
        data = self._load_domain(domain)
        injections = []
        for principle in data.get("principles", []):
            injection = principle.get("prompt_injection", "").strip()
            if injection:
                injections.append(injection)
        return injections

    # ── Core compilation logic ────────────────────────────────────────────────

    async def _compile_principles(
        self,
        domain: str,
        min_weight: float,
        triggers: Optional[List[str]],
    ) -> List[CompiledPrinciple]:
        """
        Load, filter, and compile KB principles into CompiledPrinciple objects.

        Steps:
          1. Load domain JSON via the kb_loader singleton.
          2. Filter by weight >= min_weight.
          3. If triggers given, further filter rules within each principle.
          4. Compile each matching principle into a formatted system_rule string.
          5. Sort by descending weight (highest importance first in the prompt).
        """
        await asyncio.sleep(0)  # keep coroutine non-blocking

        data = self._load_domain(domain)
        if not data:
            logger.warning("Domain not found in KB", domain=domain)
            return []

        principles = data.get("principles", [])
        compiled: List[CompiledPrinciple] = []

        for principle in principles:
            weight = principle.get("weight", 0.0)
            if weight < min_weight:
                continue

            rules_to_include = self._filter_rules(principle, triggers)
            if not rules_to_include and triggers:
                # Trigger filter active but no matching rules → skip principle
                continue

            system_rule = self._format_system_rule(principle, rules_to_include)

            compiled.append(
                CompiledPrinciple(
                    principle_id=principle.get("id", "UNKNOWN"),
                    principle_name=principle.get("name", "Unnamed Principle"),
                    weight=weight,
                    system_rule=system_rule,
                    raw=principle,
                )
            )

        # Sort by weight descending — highest priority principles appear first
        compiled.sort(key=lambda p: p.weight, reverse=True)

        logger.info(
            "Principles compiled",
            domain=domain,
            total=len(principles),
            compiled=len(compiled),
            min_weight=min_weight,
        )
        return compiled

    def _filter_rules(
        self,
        principle: Dict[str, Any],
        triggers: Optional[List[str]],
    ) -> List[Dict[str, Any]]:
        """
        Return the rules list for a principle, optionally filtered by triggers.
        If no triggers specified, return all rules sorted by priority.
        """
        rules = principle.get("rules", [])
        if triggers:
            rules = [
                r for r in rules
                if r.get("trigger") in triggers
            ]
        # Sort by priority ascending (1 = highest)
        return sorted(rules, key=lambda r: r.get("priority", 99))

    def _format_system_rule(
        self,
        principle: Dict[str, Any],
        rules: List[Dict[str, Any]],
    ) -> str:
        """
        Compile a principle into a formatted, human-readable system rule block.

        Output format (designed for LLM injection):
        ─────────────────────────────────────────────
        [PRINCIPLE: Cognitive Load Theory | weight: 0.92]
        Source: Sweller, J. (1988)...
        Core instruction: Minimize cognitive overload: use chunked...

        Rules to apply:
          • [CLT-001-R1] split_into_chunks
            Break content into ≤5 bullet points per slide...
          • [CLT-001-R2] segment_reveal
            Introduce complex diagrams in stages...
        ─────────────────────────────────────────────
        """
        pid = principle.get("id", "")
        name = principle.get("name", "")
        weight = principle.get("weight", 0.0)
        source = principle.get("source", "")
        injection = principle.get("prompt_injection", "")

        header = f"[PRINCIPLE: {name} | id: {pid} | weight: {weight}]"
        lines = [header]

        if source:
            # Truncate very long citations for token efficiency
            short_source = source[:120] + "…" if len(source) > 120 else source
            lines.append(f"Source: {short_source}")

        if injection:
            lines.append(f"Core instruction: {injection}")

        if rules:
            lines.append("Rules to apply:")
            for rule in rules:
                rule_id = rule.get("rule_id", "")
                action = rule.get("action", "")
                instruction = rule.get("instruction", "")
                lines.append(f"  • [{rule_id}] {action}")
                if instruction:
                    lines.append(f"    {instruction}")

        return "\n".join(lines)

    # ── KB access ─────────────────────────────────────────────────────────────

    def _load_domain(self, domain: str) -> Dict[str, Any]:
        """
        Load domain data.  Uses the shared kb_loader singleton by default;
        falls back to a fresh KnowledgeBaseLoader if a custom path was set
        (for testing).
        """
        if self._override_path:
            # Lazy import to avoid circular deps in tests
            from app.kb.loader import KnowledgeBaseLoader
            loader = KnowledgeBaseLoader(self._override_path)
            loader.load_all()
            return loader.get(domain) or {}

        return kb_loader.get(domain) or {}