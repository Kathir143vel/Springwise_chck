"""llm_component/schemas/quality_check.py — Schema for the quality-check stage.

The QCValidation schema encodes the dual-gate contract:
  - assigned_pillars   : up to 2 strategic pillars, or a rejection sentinel.
  - passed_qc_signals  : all found credibility signals, or a rejection sentinel.
  - is_true_winner     : True only when both gates clear (no REJECTED strings).
  - reasoning          : one sentence of verbatim evidence.

Literal choices are kept in sync with the YAML system prompt so LLM output
round-trips cleanly through Pydantic structured-output binding.
"""

from __future__ import annotations

import logging
from typing import List, Literal

from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

PillarChoice = Literal[
    "Clean Energy",
    "Responsible Connectivity",
    "Sustainable Infrastructure",
    "Conscious Consumers",
    "Healthy Society",
    "Diverse Nature",
    "Circular Economy",
    "REJECTED - Irrelevant Pillar",
]

QCSignalChoice = Literal[
    "C1 - Investor Funding",
    "C2 - Government/NGO Grant",
    "C3 - University Link",
    "C4 - Peer-Reviewed Research",
    "C5 - Accelerator Program",
    "C6 - Award Recognition",
    "C7 - Corporate Partnership/Backing",
    "REJECTED - No QC Signal",
]


class QCValidation(BaseModel):
    """Structured output for one article's quality-check assessment.

    Attributes:
        assigned_pillars: 1-2 strategic pillars matched to the innovation,
            or ``['REJECTED - Irrelevant Pillar']`` when none qualify.
        passed_qc_signals: All credibility signals found in the text,
            or ``['REJECTED - No QC Signal']`` when none are present.
        is_true_winner: ``True`` only when at least one valid pillar AND
            at least one valid QC signal exist (no REJECTED strings in either).
        reasoning: One sentence quoting the exact article evidence for the
            chosen pillars and extracted QC signals.
    """

    assigned_pillars: List[PillarChoice] = Field(
        description=(
            "Select 1 or 2 most relevant pillars. "
            "If it fits none, you MUST return exactly "
            "['REJECTED - Irrelevant Pillar']."
        )
    )
    passed_qc_signals: List[QCSignalChoice] = Field(
        description=(
            "List ALL valid QC signals found in the text. "
            "Refer to the system prompt for exact QC definitions. "
            "If none are found, strictly return ['REJECTED - No QC Signal']."
        )
    )
    is_true_winner: bool = Field(
        description=(
            "Set to True ONLY if the article secured at least one valid Pillar "
            "AND at least one valid QC Signal. "
            "Set to False if either list contains a 'REJECTED' string."
        )
    )
    reasoning: str = Field(
        description=(
            "One sentence quoting the exact evidence for the chosen Pillars "
            "and the extracted QC signals."
        )
    )

    @model_validator(mode="after")
    def validate_winner_consistency(self) -> "QCValidation":
        """Validate that is_true_winner is consistent with pillar/signal lists.

        Returns:
            The validated model instance.

        Raises:
            ValueError: If is_true_winner contradicts the pillar/signal lists.
        """
        try:
            has_rejected_pillar = any("REJECTED" in p for p in self.assigned_pillars)
            has_rejected_signal = any("REJECTED" in s for s in self.passed_qc_signals)
            should_be_winner = not has_rejected_pillar and not has_rejected_signal
            if self.is_true_winner != should_be_winner:
                raise ValueError(
                    f"is_true_winner={self.is_true_winner} contradicts "
                    f"pillar/signal lists "
                    f"(rejected_pillar={has_rejected_pillar}, "
                    f"rejected_signal={has_rejected_signal})"
                )
            return self
        except ValueError as exc:
            logger.warning("QCValidation consistency warning: %s", exc)
            raise
