"""llm_component/schemas/tech_tagger.py — Pydantic schema for technology tagger."""

from __future__ import annotations

import logging
from typing import List, Literal

from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


class TechTag(BaseModel):
    """A single technology tag returned by the LLM.

    Attributes:
        name: Exact technology name as it appears in the taxonomy.
        inference: Whether the tag is explicit or inferred.
        evidence: Verbatim quote from the article justifying this tag.
        score: Confidence score in ``[0.0, 1.0]`` as returned by the LLM.
    """

    name: str = Field(
        description="Exact technology name as it appears in the taxonomy."
    )
    inference: Literal["EXPLICIT", "INFERRED"] = Field(
        description=(
            "EXPLICIT if the tag name or a direct synonym is literally present "
            "in the article; INFERRED if only the mechanism is described."
        )
    )
    evidence: str = Field(
        description=(
            "Verbatim quote copied word-for-word from the article that "
            "justifies this tag. No paraphrasing."
        )
    )
    score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Confidence score in [0.0, 1.0]. "
            "0.9-1.0 = tag explicitly central; 0.7-0.89 = explicit supporting; "
            "0.5-0.69 = inferred. Below 0.5 the LLM should not include the tag."
        ),
    )


class TechTagResponse(BaseModel):
    """Top-level response schema for technology tagger structured output.

    Attributes:
        reasoning: One line per evaluated tag with a qualification verdict.
        technologies: List of all qualified technology tags.
        not_found: ``True`` when no technology from the taxonomy was found.
    """

    reasoning: str = Field(
        description=(
            "One line per evaluated tag: tag name, QUALIFIED or REJECTED, "
            "and a one-sentence reason."
        )
    )
    technologies: List[TechTag] = Field(
        default_factory=list,
        description="List of all qualified technology tags.",
    )
    not_found: bool = Field(
        default=True,
        description=(
            "True when no technology from the taxonomy was found in the article."
        ),
    )

    @model_validator(mode="after")
    def validate_consistency(self) -> "TechTagResponse":
        """Ensure not_found is consistent with the technologies list.

        Returns:
            The validated model instance.

        Raises:
            ValueError: If not_found is False but technologies is empty.
        """
        try:
            if not self.not_found and not self.technologies:
                raise ValueError(
                    "not_found must be True when technologies list is empty"
                )
            return self
        except ValueError as exc:
            logger.warning("TechTagResponse validation warning: %s", exc)
            raise
