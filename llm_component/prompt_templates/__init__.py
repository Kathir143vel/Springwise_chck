"""llm_component/prompt_templates — Utility for loading stage prompt templates.

Each stage has a corresponding YAML file under ``yaml/`` that contains
the system prompt, human template, and metadata. Use ``load_prompt`` to
retrieve a template by stage name; the returned dict can be used to build
LangChain ``ChatPromptTemplate`` instances or raw message lists.

Legacy stage aliases are still accepted so older call sites continue to work.

Usage::

    from llm_component.prompt_templates import load_prompt

    cfg = load_prompt("innovation_classifier")
    system = cfg["system_prompt"]
    human  = cfg["human_template"]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_YAML_DIR = Path(__file__).parent / "yaml"

_LEGACY_STAGE_ALIASES: dict[str, str] = {}


class PromptTemplateLoader:
    """Loads stage prompt templates from YAML files on disk."""

    _yaml_dir: Path = _YAML_DIR
    _legacy_aliases: dict[str, str] = _LEGACY_STAGE_ALIASES

    @classmethod
    def load_prompt(cls, stage: str) -> dict[str, Any]:
        """Load the prompt configuration for *stage* from its YAML file.

        Args:
            stage: Stage identifier, e.g. ``"innovation_classifier"``.

        Returns:
            Parsed YAML contents including ``system_prompt``,
            ``human_template``, and any additional stage-specific keys.

        Raises:
            FileNotFoundError: If no YAML file exists for the given stage.
        """
        try:
            path = cls._yaml_dir / f"{stage}.yaml"
            if not path.exists() and stage in cls._legacy_aliases:
                path = cls._yaml_dir / f"{cls._legacy_aliases[stage]}.yaml"
            if not path.exists():
                raise FileNotFoundError(
                    f"No prompt template found for stage '{stage}' at {path}"
                )
            with path.open(encoding="utf-8") as fh:
                return yaml.safe_load(fh)
        except FileNotFoundError:
            raise
        except Exception as exc:
            logger.error(
                "Failed to load prompt template for stage '%s': %s", stage, exc
            )
            raise

    @classmethod
    def list_stages(cls) -> list[str]:
        """Return all stage names that have a YAML prompt file.

        Returns:
            Sorted list of stage name strings.
        """
        try:
            return sorted(p.stem for p in cls._yaml_dir.glob("*.yaml"))
        except Exception as exc:
            logger.error("Failed to list prompt stages: %s", exc)
            raise


# Module-level convenience aliases so ``from llm_component.prompt_templates
# import load_prompt`` works without instantiating the class.
load_prompt = PromptTemplateLoader.load_prompt
list_stages = PromptTemplateLoader.list_stages

__all__ = [
    "PromptTemplateLoader",
    "load_prompt",
    "list_stages",
]
