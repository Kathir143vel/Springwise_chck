"""pillar_taxonomy_component/prompts.py — Prompt templates for pillar taxonomy."""

from __future__ import annotations

import logging
from typing import Any

from artifacts.loader import PillarTag
from llm_component.prompt_templates import load_prompt

logger = logging.getLogger(__name__)


class PillarPromptBuilder:
    """Builds dynamic system and human prompts for the pillar classifier stage.

    Loads the static YAML prompt configuration and provides methods to
    inject the taxonomy at runtime so each call receives the full allowed
    pillar / sub-pillar list.
    """

    try:
        _prompt_cfg: dict[str, Any] = load_prompt("pillar_taxonomy_component")
        _system_prompt_prefix: str = _prompt_cfg["system_prompt_prefix"]
        _classification_rules: str = _prompt_cfg["classification_rules"]
        _human_template: str = _prompt_cfg["human_template"]
    except Exception as _exc:
        logger.error("Failed to load pillar prompt config: %s", _exc)
        raise

    @staticmethod
    def _build_taxonomy_block(pillars: list[PillarTag]) -> str:
        """Render the pillar taxonomy as a structured text block.

        Args:
            pillars: Loaded list of PillarTag dataclasses.

        Returns:
            Multi-line string listing all pillars and their sub-pillars.
        """
        try:
            lines = ["ALLOWED PILLARS AND SUB-PILLARS (use ONLY these exact strings):"]
            for i, pillar in enumerate(pillars, 1):
                lines.append(f'\n{i}. Pillar: "{pillar.name}"')
                lines.append(f"   Scope: {pillar.scope}")
                lines.append("   Sub-pillars:")
                for sp in pillar.sub_pillars:
                    kw_str = ", ".join(f'"{k}"' for k in sp.keywords)
                    lines.append(f'     • "{sp.name}" — {sp.scope}')
                    lines.append(f"       keywords: {kw_str}")
            return "\n".join(lines)
        except Exception as exc:
            logger.error("Failed to build taxonomy block: %s", exc)
            raise

    @classmethod
    def build_system_prompt(cls, pillars: list[PillarTag]) -> str:
        """Assemble the full system prompt with the injected taxonomy.

        Args:
            pillars: Loaded list of PillarTag dataclasses.

        Returns:
            Complete system prompt string.
        """
        try:
            return (
                cls._system_prompt_prefix
                + "\n\n"
                + cls._build_taxonomy_block(pillars)
                + "\n"
                + cls._classification_rules
            )
        except Exception as exc:
            logger.error("Failed to build system prompt: %s", exc)
            raise

    @classmethod
    def build_human_message(cls, article: str) -> str:
        """Format the human turn message with the article text.

        Args:
            article: Cleaned article body string.

        Returns:
            Formatted human message string.
        """
        try:
            return cls._human_template.format(article=article)
        except Exception as exc:
            logger.error("Failed to build human message: %s", exc)
            raise
