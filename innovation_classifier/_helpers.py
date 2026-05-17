"""innovation_classifier/_helpers.py — Row processor for the innovation classifier."""

from __future__ import annotations

from typing import Any

import pandas as pd
from loguru import logger as log

from config import settings
from llm_component.schemas import InnovationVerdict
from utils import call_with_retry

INNOV_OUTPUT_COLS: list[str] = [
    "is_innovation",
    "innov_reasoning",
    "innov_error",
]

_ERROR_ROW: dict[str, Any] = {
    "is_innovation": False,
    "innov_reasoning": "",
}


class InnovationRowProcessor:
    """Processes individual article rows through the innovation classifier."""

    @staticmethod
    def _invoke(chain: Any, content: str) -> InnovationVerdict:
        """Invoke the structured LLM chain with article content.

        Args:
            chain: LangChain Runnable bound to InnovationVerdict.
            content: Article text to classify.

        Returns:
            Validated InnovationVerdict instance.
        """
        try:
            return chain.invoke({"content": content})
        except Exception as exc:
            log.error("InnovationRowProcessor._invoke failed: {}", exc)
            raise

    @classmethod
    def process_row(
        cls,
        chain: Any,
        row: pd.Series,
        idx: int,
    ) -> dict[str, Any]:
        """Classify a single article row as an innovation or not.

        Args:
            chain: LangChain Runnable bound to InnovationVerdict.
            row: Single DataFrame row with an ``article`` field.
            idx: Original DataFrame index used for logging.

        Returns:
            Dict with ``is_innovation``, ``innov_reasoning``, and
            ``innov_error`` keys.
        """
        try:
            text = str(row.get("article", "")).strip()
            if not text:
                return {**_ERROR_ROW, "innov_error": "Empty article."}

            if len(text) > settings.text.max_body_chars:
                text = text[: settings.text.max_body_chars]
                log.debug(
                    "[row {}] Article truncated to {} chars",
                    idx,
                    settings.text.max_body_chars,
                )

            result = call_with_retry(cls._invoke, chain, text, idx=idx)
        except Exception as exc:
            log.error("[row {}] LLM call failed: {}", idx, exc)
            return {**_ERROR_ROW, "innov_error": f"LLM call failed: {exc}"}

        if not isinstance(result, InnovationVerdict):
            return {
                **_ERROR_ROW,
                "innov_error": (f"Unexpected result type: {type(result).__name__}"),
            }

        log.debug("[row {}] innovation={}", idx, result.is_innovation)
        return {
            "is_innovation": result.is_innovation,
            "innov_reasoning": result.reasoning,
            "innov_error": "",
        }
