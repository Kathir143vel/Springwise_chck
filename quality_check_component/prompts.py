"""quality_check_component/prompts.py — Prompt loader for the quality-check stage.

Loads the static YAML configuration and exposes ``QC_PROMPT`` as a ready-to-use
``ChatPromptTemplate`` that the checker binds to the structured-output chain.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from llm_component.prompt_templates import load_prompt

logger = logging.getLogger(__name__)


class QCPromptBuilder:
    """Loads and builds the ChatPromptTemplate for the quality-check stage.

    Reads ``quality_check_component.yaml`` once at import time so repeated
    chain constructions within the same process incur no extra I/O.
    """

    try:
        _prompt_cfg: dict[str, Any] = load_prompt("quality_check_component")
        _system_prompt: str = _prompt_cfg["system_prompt"]
        _human_template: str = _prompt_cfg["human_template"]
    except Exception as _exc:
        logger.error("Failed to load quality_check prompt config: %s", _exc)
        raise

    @classmethod
    def build(cls) -> ChatPromptTemplate:
        """Return a ``ChatPromptTemplate`` ready for structured-output binding.

        Returns:
            ``ChatPromptTemplate`` with ``system`` and ``human`` turns
            populated from the YAML config.

        Raises:
            Exception: If prompt construction fails.
        """
        try:
            return ChatPromptTemplate.from_messages(
                [
                    ("system", cls._system_prompt),
                    ("human", cls._human_template),
                ]
            )
        except Exception as exc:
            logger.error("Failed to build QC ChatPromptTemplate: %s", exc)
            raise


# Module-level convenience — checker.py imports this directly.
QC_PROMPT: ChatPromptTemplate = QCPromptBuilder.build()
