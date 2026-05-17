"""quality_check_component/_helpers.py — Row processor for the quality-check stage."""

from __future__ import annotations

from typing import Any

import pandas as pd
from loguru import logger as log

from config import settings
from llm_component.schemas import QCValidation
from utils import call_with_retry

QC_OUTPUT_COLS: list[str] = [
    "qc_assigned_pillars",
    "qc_passed_signals",
    "qc_is_winner",
    "qc_reasoning",
    "qc_error",
]

_ERROR_ROW: dict[str, Any] = {
    "qc_assigned_pillars": "",
    "qc_passed_signals": "",
    "qc_is_winner": False,
    "qc_reasoning": "",
}


class QCRowProcessor:
    """Processes individual article rows through the quality-check stage."""

    @staticmethod
    def _invoke(chain: Any, content: str) -> QCValidation:
        """Invoke the structured LLM chain with article content.

        Args:
            chain: LangChain Runnable bound to QCValidation.
            content: Article text to quality-check.

        Returns:
            Validated QCValidation instance.
        """
        try:
            return chain.invoke({"content": content})
        except Exception as exc:
            log.error("QCRowProcessor._invoke failed: {}", exc)
            raise

    @classmethod
    def process_row(
        cls,
        chain: Any,
        row: pd.Series,
        idx: int,
    ) -> dict[str, Any]:
        """Quality-check a single article row through the dual-gate pipeline.

        Args:
            chain: LangChain Runnable bound to QCValidation.
            row: Single DataFrame row with an ``article`` field.
            idx: Original DataFrame index used for logging.

        Returns:
            Dict with all QC_OUTPUT_COLS keys populated.
        """
        try:
            text = str(row.get("article", "")).strip()
            if not text:
                log.warning("[row {}] Empty article — skipping QC", idx)
                return {**_ERROR_ROW, "qc_error": "Empty article."}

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
            return {**_ERROR_ROW, "qc_error": f"LLM call failed: {exc}"}

        if not isinstance(result, QCValidation):
            return {
                **_ERROR_ROW,
                "qc_error": (f"Unexpected result type: {type(result).__name__}"),
            }

        log.debug(
            "[row {}] qc_is_winner={} pillars={} signals={}",
            idx,
            result.is_true_winner,
            result.assigned_pillars,
            result.passed_qc_signals,
        )
        return {
            "qc_assigned_pillars": " | ".join(result.assigned_pillars),
            "qc_passed_signals": " | ".join(result.passed_qc_signals),
            "qc_is_winner": result.is_true_winner,
            "qc_reasoning": result.reasoning,
            "qc_error": "",
        }
