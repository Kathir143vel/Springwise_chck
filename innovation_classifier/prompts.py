"""innovation_classifier/prompts.py — Prompt templates for the innovation classifier."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from llm_component.prompt_templates import load_prompt

logger = logging.getLogger(__name__)


class InnovationPromptBuilder:
    """Builds LangChain prompt templates for the innovation classifier stage.

    Loads the YAML prompt configuration on class initialisation and
    exposes the assembled :class:`ChatPromptTemplate` as a class attribute.
    """

    try:
        _prompt_cfg: dict[str, Any] = load_prompt("innovation_classifier")
        SYSTEM_PROMPT: str = _prompt_cfg["system_prompt"]
        _human_template: str = _prompt_cfg["human_template"]

        INNOVATION_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", _human_template),
            ]
        )
    except Exception as _exc:
        logger.error("Failed to build innovation prompt: %s", _exc)
        raise


# Module-level alias so ``from .prompts import INNOVATION_PROMPT`` works.
INNOVATION_PROMPT: ChatPromptTemplate = InnovationPromptBuilder.INNOVATION_PROMPT
