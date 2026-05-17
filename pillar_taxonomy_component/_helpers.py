"""pillar_taxonomy_component/_helpers.py — Row processor for the pillar classifier."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from loguru import logger as log

from artifacts.loader import PillarTag
from config import settings
from llm_component.schemas import ClassificationResponse, PillarClassification
from utils import call_with_retry

from .prompts import PillarPromptBuilder

module_logger = logging.getLogger(__name__)

PILLAR_OUTPUT_COLS: list[str] = [
    "pillar",
    "sub_pillar",
    "confidence",
    "reason",
    "pillar_error",
]

_MIN_CONFIDENCE: float = 0.40

_ERROR_ROW: dict[str, Any] = {
    "pillar": "",
    "sub_pillar": "",
    "confidence": "",
    "reason": "",
}


class PillarRowProcessor:
    """Processes individual article rows through the pillar taxonomy classifier."""

    @staticmethod
    def build_permitted_sets(
        pillars: list[PillarTag],
    ) -> tuple[set[str], set[str]]:
        """Extract permitted pillar and sub-pillar name sets from the taxonomy.

        Args:
            pillars: Loaded list of PillarTag dataclass instances.

        Returns:
            Tuple of (permitted_sub_pillars, permitted_pillars) name sets.
        """
        try:
            permitted_pillars = {p.name for p in pillars}
            permitted_sub = {sp.name for p in pillars for sp in p.sub_pillars}
            return permitted_sub, permitted_pillars
        except Exception as exc:
            module_logger.error("build_permitted_sets failed: %s", exc)
            raise

    @staticmethod
    def _validate_and_format(
        response: ClassificationResponse,
        idx: int,
        permitted_sub_pillars: set[str],
        permitted_pillars: set[str],
    ) -> dict[str, Any]:
        """Validate a ClassificationResponse and produce the output row dict.

        Applies confidence threshold, permitted-set filtering, deduplication,
        and empty-reason filtering.

        Args:
            response: Structured LLM output to validate.
            idx: Row index used in log messages.
            permitted_sub_pillars: Valid sub-pillar names from the taxonomy.
            permitted_pillars: Valid pillar names from the taxonomy.

        Returns:
            Dict with all PILLAR_OUTPUT_COLS keys populated.
        """
        try:
            above = [
                c for c in response.classifications if c.confidence >= _MIN_CONFIDENCE
            ]

            seen_best: dict[tuple[str, str], PillarClassification] = {}
            for c in above:
                key = (c.pillar, c.sub_pillar)
                if key not in seen_best or c.confidence > seen_best[key].confidence:
                    seen_best[key] = c

            accepted: list[PillarClassification] = []
            dropped: list[str] = []

            for c in seen_best.values():
                tag_label = f"{c.pillar} / {c.sub_pillar}"
                if c.pillar not in permitted_pillars:
                    dropped.append(tag_label)
                    log.warning(
                        "[row {}] Non-permitted pillar dropped: '{}'",
                        idx,
                        c.pillar,
                    )
                    continue
                if c.sub_pillar not in permitted_sub_pillars:
                    dropped.append(tag_label)
                    log.warning(
                        "[row {}] Non-permitted sub-pillar dropped: '{}'",
                        idx,
                        c.sub_pillar,
                    )
                    continue
                if not c.reason:
                    dropped.append(tag_label)
                    log.warning(
                        "[row {}] Empty reason for '{}' — dropped",
                        idx,
                        c.sub_pillar,
                    )
                    continue
                accepted.append(c)

            reason_note = (
                f" | Dropped (not-permitted/empty reason): {dropped}" if dropped else ""
            )

            if not accepted:
                return {
                    **_ERROR_ROW,
                    "pillar_error": (
                        f"No valid classifications returned.{reason_note}"
                    ),
                }

            return {
                "pillar": "|".join(c.pillar for c in accepted),
                "sub_pillar": "|".join(c.sub_pillar for c in accepted),
                "confidence": "|".join(str(round(c.confidence, 3)) for c in accepted),
                "reason": "|".join(c.reason for c in accepted) + reason_note,
                "pillar_error": "",
            }
        except Exception as exc:
            log.error("[row {}] _validate_and_format error: {}", idx, exc)
            raise

    @staticmethod
    def _invoke(
        chain: Any,
        messages: list[Any],
    ) -> ClassificationResponse:
        """Invoke the structured LLM chain with a message list.

        Args:
            chain: LangChain Runnable bound to ClassificationResponse.
            messages: List of SystemMessage / HumanMessage objects.

        Returns:
            Validated ClassificationResponse instance.
        """
        try:
            return chain.invoke(messages)
        except Exception as exc:
            log.error("PillarRowProcessor._invoke failed: {}", exc)
            raise

    @classmethod
    def process_row(
        cls,
        chain: Any,
        row: pd.Series,
        idx: int,
        pillars: list[PillarTag],
        permitted_sub_pillars: set[str],
        permitted_pillars: set[str],
    ) -> dict[str, Any]:
        """Classify a single article row into sustainability pillars.

        Args:
            chain: LangChain Runnable bound to ClassificationResponse.
            row: Single DataFrame row with a ``classifier_input`` field.
            idx: Original DataFrame index used for logging.
            pillars: Loaded pillar taxonomy.
            permitted_sub_pillars: Valid sub-pillar names.
            permitted_pillars: Valid pillar names.

        Returns:
            Dict with all PILLAR_OUTPUT_COLS keys populated.
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        try:
            text = str(row.get("classifier_input", "")).strip()
            if not text:
                return {**_ERROR_ROW, "pillar_error": "Empty classifier_input."}

            truncated = len(text) > settings.text.max_body_chars
            if truncated:
                cut = text[: settings.text.max_body_chars]
                last_period = cut.rfind(". ")
                boundary = int(settings.text.max_body_chars * 0.7)
                text = cut[: last_period + 1] if last_period > boundary else cut + "..."
                log.debug(
                    "[row {}] Article truncated to {} chars",
                    idx,
                    settings.text.max_body_chars,
                )

            system_prompt = PillarPromptBuilder.build_system_prompt(pillars)
            human_msg = PillarPromptBuilder.build_human_message(text)
            messages: list[Any] = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_msg),
            ]

            result: ClassificationResponse = call_with_retry(
                cls._invoke, chain, messages, idx=idx
            )
        except Exception as exc:
            log.error("[row {}] LLM call failed: {}", idx, exc)
            return {**_ERROR_ROW, "pillar_error": f"LLM call failed: {exc}"}

        output = cls._validate_and_format(
            result, idx, permitted_sub_pillars, permitted_pillars
        )
        if truncated:
            output["reason"] = "[truncated] " + output.get("reason", "")
        return output
