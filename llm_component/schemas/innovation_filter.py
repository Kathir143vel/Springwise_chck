"""llm_component/schemas/innovation_filter.py — Schema for innovation filter."""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


class InnovationVerdict(BaseModel):
    """Single-flag classification verdict for one article.

    Attributes:
        reasoning: 1-2 sentence analysis of the article's innovation status.
        is_innovation: ``True`` only if the article describes a specific
            functional system or technology being built.
    """

    reasoning: str = Field(
        description=(
            "Write a 1-2 sentence analysis evaluating if the article describes "
            "a concrete, functional system (Condition A) and checking the "
            "Exclusion Criteria. Do this first."
        )
    )
    is_innovation: bool = Field(
        description=(
            "True ONLY IF the article describes a specific functional system or "
            "technology being built. False if it hits any exclusion criteria or "
            "is just general corporate news."
        )
    )

    @model_validator(mode="after")
    def validate_reasoning_present(self) -> "InnovationVerdict":
        """Ensure reasoning is non-empty when is_innovation is True.

        Returns:
            The validated model instance.

        Raises:
            ValueError: If is_innovation is True but reasoning is empty.
        """
        try:
            if self.is_innovation and not self.reasoning.strip():
                raise ValueError(
                    "reasoning must be non-empty when is_innovation is True"
                )
            return self
        except ValueError as exc:
            logger.warning("InnovationVerdict validation warning: %s", exc)
            raise
