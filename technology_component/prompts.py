"""technology_component/prompts.py — Prompt templates for the technology component."""

from __future__ import annotations

import logging
from typing import Any

from artifacts.loader import TaxonomyLoader
from llm_component.prompt_templates import load_prompt

logger = logging.getLogger(__name__)


class TechPromptBuilder:
    """Builds LangChain-compatible prompts for the technology-tagging stage.

    Loads the YAML prompt configuration at class definition time and
    exposes helpers to inject the taxonomy JSON into the human turn.
    """

    try:
        _prompt_cfg: dict[str, Any] = load_prompt("technology_component")
        SYSTEM_PROMPT: str = _prompt_cfg["system_prompt"]
        _human_template: str = _prompt_cfg["human_template"]
    except Exception as _exc:
        logger.error("Failed to load technology prompt config: %s", _exc)
        raise

    @classmethod
    def build_human_message(cls, article: str, taxonomy: list[dict[str, Any]]) -> str:
        """Format the human turn message with taxonomy JSON and article text.

        Args:
            article: Cleaned article body string.
            taxonomy: Loaded technology taxonomy list of dicts.

        Returns:
            Formatted human message string ready for the LLM.
        """
        try:
            return cls._human_template.format(
                taxonomy_json=TaxonomyLoader.serialise_taxonomy(taxonomy),
                article=article,
            )
        except Exception as exc:
            logger.error("Failed to build human message: %s", exc)
            raise
