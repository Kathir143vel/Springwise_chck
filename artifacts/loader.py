"""artifacts/loader.py — Single source of truth for loading artifact JSON files.

Both ``technology_component`` and ``pillar_taxonomy_component`` call
``load_taxonomy()`` / ``load_pillar_taxonomy()`` from here.

The technology taxonomy (technology.json) uses: name / definition / keywords.
The pillar taxonomy (taxonomy.json) uses: name / scope / sub_pillars / keywords.

Public API:
    load_taxonomy(path) -> list[dict]
    load_pillar_taxonomy(path) -> list[PillarTag]
    get_permitted_names(taxonomy) -> set[str]
    serialise_taxonomy(taxonomy) -> str   (compact JSON for LLM prompts)

Internal:
    SubPillarTag  -- dataclass for pillar sub-entries.
    PillarTag     -- dataclass for pillar taxonomy entries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger as log


@dataclass
class SubPillarTag:
    """Single sub-pillar entry loaded from taxonomy.json.

    Attributes:
        name: Display name of the sub-pillar.
        scope: Textual scope description.
        keywords: Associated matching keywords.
    """

    name: str
    scope: str
    keywords: list[str] = field(default_factory=list)


@dataclass
class PillarTag:
    """Single pillar entry loaded from taxonomy.json.

    Attributes:
        name: Display name of the pillar.
        scope: Textual scope description.
        sub_pillars: Child sub-pillar entries.
    """

    name: str
    scope: str
    sub_pillars: list[SubPillarTag] = field(default_factory=list)


class TaxonomyLoader:
    """Loads and validates taxonomy JSON files for the pipeline.

    Provides static helpers for loading technology and pillar taxonomies
    from disk, normalising their fields, and serialising them for LLM
    prompt injection.
    """

    _REQUIRED_FIELDS: frozenset[str] = frozenset({"name"})

    @staticmethod
    def _normalise_keywords(value: Any) -> list[str]:
        """Tolerate both list syntax and comma-separated strings.

        Args:
            value: Raw keyword value from JSON.

        Returns:
            Normalised list of keyword strings.
        """
        if not value:
            return []
        if isinstance(value, str):
            return [k.strip() for k in value.split(",") if k.strip()]
        return [str(k) for k in value]

    @staticmethod
    def _parse_pillar(data: dict[str, Any]) -> PillarTag:
        """Parse a single pillar dict into a PillarTag dataclass.

        Args:
            data: Raw pillar dict from JSON.

        Returns:
            Populated PillarTag instance.
        """
        try:
            sub_pillars = [
                SubPillarTag(
                    name=sp["name"],
                    scope=sp.get("scope", ""),
                    keywords=TaxonomyLoader._normalise_keywords(sp.get("keywords", [])),
                )
                for sp in data.get("sub_pillars", [])
            ]
            return PillarTag(
                name=data["name"],
                scope=data.get("scope", ""),
                sub_pillars=sub_pillars,
            )
        except Exception as exc:
            log.error("Failed to parse pillar entry: {}", exc)
            raise

    @classmethod
    def load_taxonomy(cls, path: str | Path) -> list[dict[str, Any]]:
        """Load and validate the technology taxonomy JSON file.

        The JSON must contain a top-level ``tags`` key. Each entry must have
        ``name``; ``keywords`` is normalised to always be a list.

        Args:
            path: Filesystem path to the technology taxonomy JSON.

        Returns:
            Validated tag dicts with ``keywords`` always a list.

        Raises:
            FileNotFoundError: If the taxonomy file does not exist.
            ValueError: If the file has no ``tags`` entries or a required
                field is missing.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        path = Path(path)
        try:
            if not path.exists():
                raise FileNotFoundError(
                    f"Technology taxonomy file not found: {path.resolve()}\n"
                    "Check taxonomy_path in config/config.yaml."
                )

            with path.open(encoding="utf-8") as fh:
                raw = json.load(fh)

            tags_raw: list[dict[str, Any]] = raw.get("tags", [])
            if not tags_raw:
                raise ValueError(
                    f"Technology taxonomy file '{path}' has no 'tags' entries. "
                    "Ensure the JSON contains a top-level 'tags' list."
                )

            tags: list[dict[str, Any]] = []
            for i, tag in enumerate(tags_raw):
                missing = cls._REQUIRED_FIELDS - tag.keys()
                if missing:
                    raise ValueError(
                        f"Tag at index {i} ('{tag.get('name', '<unnamed>')}') "
                        f"is missing required fields: {missing}"
                    )
                normalised = dict(tag)
                normalised["keywords"] = cls._normalise_keywords(
                    tag.get("keywords", [])
                )
                tags.append(normalised)

            log.info("Loaded {} tags from {}", len(tags), path)
            return tags
        except (FileNotFoundError, ValueError, json.JSONDecodeError):
            raise
        except Exception as exc:
            log.error("Unexpected error loading taxonomy from {}: {}", path, exc)
            raise

    @classmethod
    def load_pillar_taxonomy(cls, path: str | Path) -> list[PillarTag]:
        """Load and validate the pillar taxonomy JSON into PillarTag dataclasses.

        The JSON must contain a top-level ``pillars`` key, or use top-level
        keys as pillar names (legacy dict format).

        Args:
            path: Filesystem path to the pillar taxonomy JSON.

        Returns:
            List of parsed PillarTag instances.

        Raises:
            FileNotFoundError: If the taxonomy file does not exist.
            ValueError: If the file is empty or the ``pillars`` list is empty.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        path = Path(path)
        try:
            if not path.exists():
                raise FileNotFoundError(
                    f"Pillar taxonomy file not found: {path.resolve()}\n"
                    "Check pillar_taxonomy_path in config/config.yaml."
                )

            with path.open(encoding="utf-8") as fh:
                raw = json.load(fh)

            if not raw:
                raise ValueError(f"Pillar taxonomy file '{path}' is empty or invalid.")

            if "pillars" in raw:
                pillars_raw = raw["pillars"]
                if not pillars_raw:
                    raise ValueError(
                        f"Pillar taxonomy file '{path}' has an empty 'pillars' list."
                    )
                pillars = [cls._parse_pillar(p) for p in pillars_raw]
            else:
                pillars = []
                for pillar_name, pillar_data in raw.items():
                    sub_pillars = [
                        SubPillarTag(
                            name=sp_name,
                            scope=sp_data.get("scope", ""),
                            keywords=cls._normalise_keywords(
                                sp_data.get("keywords", [])
                            ),
                        )
                        for sp_name, sp_data in (
                            pillar_data.get("sub_pillars") or {}
                        ).items()
                    ]
                    pillars.append(
                        PillarTag(
                            name=pillar_name,
                            scope=pillar_data.get("scope", ""),
                            sub_pillars=sub_pillars,
                        )
                    )

            n_sub = sum(len(p.sub_pillars) for p in pillars)
            log.info(
                "Loaded {} pillars / {} sub-pillars from {}",
                len(pillars),
                n_sub,
                path,
            )
            return pillars
        except (FileNotFoundError, ValueError, json.JSONDecodeError):
            raise
        except Exception as exc:
            log.error("Unexpected error loading pillar taxonomy from {}: {}", path, exc)
            raise

    @staticmethod
    def get_permitted_names(taxonomy: list[dict[str, Any]]) -> set[str]:
        """Return the set of valid tag names from a loaded taxonomy list.

        Args:
            taxonomy: List of tag dicts as returned by :meth:`load_taxonomy`.

        Returns:
            Set of permitted tag name strings.
        """
        return {tag["name"] for tag in taxonomy}

    @staticmethod
    def serialise_taxonomy(taxonomy: list[dict[str, Any]]) -> str:
        """Render the taxonomy as compact JSON for injection into LLM prompts.

        Args:
            taxonomy: List of tag dicts as returned by :meth:`load_taxonomy`.

        Returns:
            Pretty-printed JSON string.
        """
        return json.dumps([dict(tag) for tag in taxonomy], indent=2, ensure_ascii=False)
