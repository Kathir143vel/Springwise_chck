"""llm_component/schemas/pillar_classifier.py — Schema for pillar classifier."""

from __future__ import annotations

import logging
from typing import List

from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


class PillarClassification(BaseModel):
    """A single sustainability pillar classification for one article.

    Attributes:
        pillar: Exact pillar name matching an entry in the loaded taxonomy.
        sub_pillar: Exact sub-pillar name, a child of the assigned pillar.
        confidence: Confidence score in ``[0.40, 1.00]``.
        reason: One precise sentence justifying this classification.
    """

    pillar: str = Field(
        description=("Exact pillar name — must match an entry in the loaded taxonomy.")
    )
    sub_pillar: str = Field(
        description=(
            "Exact sub-pillar name — must be a child of the assigned pillar "
            "in the loaded taxonomy."
        )
    )
    confidence: float = Field(
        ge=0.40,
        le=1.00,
        description=(
            "Confidence score in [0.40, 1.00]. "
            "0.85-1.00 = central subject; 0.60-0.84 = substantive secondary; "
            "0.40-0.59 = peripheral (generally omit)."
        ),
    )
    reason: str = Field(
        description=(
            "One precise sentence (10-30 words) describing the specific "
            "innovation, research finding, or sustainability impact that "
            "justifies this classification."
        )
    )


class ClassificationResponse(BaseModel):
    """Top-level response schema for pillar classifier structured output.

    Attributes:
        classifications: All pillar + sub-pillar assignments for this article.
    """

    classifications: List[PillarClassification] = Field(
        default_factory=list,
        description=(
            "All pillar + sub-pillar assignments for this article. "
            "Empty list when the article has no meaningful sustainability "
            "relevance."
        ),
    )

    @model_validator(mode="after")
    def validate_classifications(self) -> "ClassificationResponse":
        """Validate that each classification has a non-empty reason.

        Returns:
            The validated model instance.

        Raises:
            ValueError: If any classification is missing a reason.
        """
        try:
            empty_reason = [
                c.pillar for c in self.classifications if not c.reason.strip()
            ]
            if empty_reason:
                raise ValueError(f"Empty reason for pillars: {empty_reason}")
            return self
        except ValueError as exc:
            logger.warning("ClassificationResponse validation warning: %s", exc)
            raise
