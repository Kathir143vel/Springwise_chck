"""technology_component/_helpers.py — Row processor for the technology tagger."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger as log

from config import settings
from llm_component.schemas import TechTag, TechTagResponse
from utils import call_with_retry

from .prompts import TechPromptBuilder

module_logger = logging.getLogger(__name__)

TECH_OUTPUT_COLS: list[str] = [
    "technology",
    "tech_score",
    "tech_reasoning",
    "tech_not_found",
    "tech_error",
]

_ERROR_ROW: dict[str, Any] = {
    "technology": "Not_Found",
    "tech_score": "Not_Found",
    "tech_not_found": True,
}


class TechRowProcessor:
    """Processes individual article rows through the technology tagger."""

    @staticmethod
    def _validate_and_format(
        response: TechTagResponse,
        idx: int,
        permitted: set[str],
    ) -> dict[str, Any]:
        """Validate a TechTagResponse and produce the output row dict.

        Applies permitted-set filtering, empty-evidence filtering, and
        deduplication.

        Args:
            response: Structured LLM output to validate.
            idx: Row index used in log messages.
            permitted: Set of valid technology names from the taxonomy.

        Returns:
            Dict with all TECH_OUTPUT_COLS keys populated.
        """
        try:
            llm_reasoning = (
                "\n".join(str(i) for i in response.reasoning)
                if isinstance(response.reasoning, list)
                else str(response.reasoning)
            )

            dropped: list[str] = []
            valid: list[TechTag] = []

            for tag in response.technologies:
                if not tag.evidence.strip():
                    dropped.append(tag.name)
                    continue
                if tag.name not in permitted:
                    log.warning(
                        "[row {}] Non-permitted tag dropped: '{}'",
                        idx,
                        tag.name,
                    )
                    dropped.append(tag.name)
                    continue
                valid.append(tag)

            seen: set[str] = set()
            deduped: list[TechTag] = []
            for t in valid:
                if t.name in seen:
                    log.warning("[row {}] Duplicate '{}' — dropped", idx, t.name)
                    dropped.append(t.name)
                    continue
                seen.add(t.name)
                deduped.append(t)

            not_found = len(deduped) == 0 or response.not_found

            if deduped:
                lines = [
                    f"{t.name} | QUALIFIED(score={round(t.score, 3)})"
                    f" | {t.inference}"
                    for t in deduped
                ]
                if dropped:
                    lines.append(f"Dropped (non-permitted/empty/duplicate): {dropped}")
                lines.append(f"LLM_RAW_REASONING: {llm_reasoning}")
                reasoning = "\n".join(lines)
            else:
                reasoning = llm_reasoning
                if dropped:
                    reasoning += (
                        f" | Dropped (non-permitted/empty/duplicate): {dropped}"
                    )

            tags_str = "Not_Found" if not_found else ";".join(t.name for t in deduped)
            scores_str = (
                "Not_Found"
                if not_found
                else ";".join(str(round(t.score, 3)) for t in deduped)
            )

            return {
                "technology": tags_str,
                "tech_score": scores_str,
                "tech_reasoning": reasoning,
                "tech_not_found": not_found,
                "tech_error": "",
            }
        except Exception as exc:
            log.error("[row {}] _validate_and_format error: {}", idx, exc)
            raise

    @staticmethod
    def _invoke(chain: Any, messages: list[Any]) -> TechTagResponse:
        """Invoke the structured LLM chain with a message list.

        Args:
            chain: LangChain Runnable bound to TechTagResponse.
            messages: List of SystemMessage / HumanMessage objects.

        Returns:
            Validated TechTagResponse instance.
        """
        try:
            return chain.invoke(messages)
        except Exception as exc:
            log.error("TechRowProcessor._invoke failed: {}", exc)
            raise

    @classmethod
    def process_row(
        cls,
        chain: Any,
        row: pd.Series,
        idx: int,
        taxonomy: list[dict[str, Any]],
        permitted: set[str],
    ) -> dict[str, Any]:
        """Tag a single article row with technology taxonomy entries.

        Args:
            chain: LangChain Runnable bound to TechTagResponse.
            row: Single DataFrame row with an ``article`` field.
            idx: Original DataFrame index used for logging.
            taxonomy: Loaded technology taxonomy list of dicts.
            permitted: Set of valid technology names.

        Returns:
            Dict with all TECH_OUTPUT_COLS keys populated.
        """
        try:
            text = str(row.get("article", "")).strip()
            if not text:
                return {
                    **_ERROR_ROW,
                    "tech_reasoning": "",
                    "tech_error": "Empty article.",
                }

            truncated = len(text) > settings.text.max_body_chars
            if truncated:
                text = text[: settings.text.max_body_chars] + "\n[Article truncated]"

            human_msg = TechPromptBuilder.build_human_message(text, taxonomy)
            messages: list[Any] = [
                SystemMessage(content=TechPromptBuilder.SYSTEM_PROMPT),
                HumanMessage(content=human_msg),
            ]

            result: TechTagResponse = call_with_retry(
                cls._invoke, chain, messages, idx=idx
            )
        except Exception as exc:
            log.error("[row {}] Failed after retries: {}", idx, exc)
            return {
                **_ERROR_ROW,
                "tech_reasoning": "",
                "tech_error": f"Failed after retries: {exc}",
            }

        output = cls._validate_and_format(result, idx, permitted)
        if truncated:
            output["tech_reasoning"] = "[truncated] " + output.get("tech_reasoning", "")
        return output
