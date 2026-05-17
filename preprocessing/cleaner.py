"""preprocessing/cleaner.py — Per-article text cleaning and field extraction.

``ArticleCleaner.preprocess`` is the public row-level transform: it takes a
raw ``pd.Series`` and returns a clean dict ready for downstream LLM stages.
No I/O, no logging side-effects.
"""

from __future__ import annotations

import hashlib
import html

import pandas as pd
from loguru import logger

from ._language import LanguageDetector
from ._text_utils import TextCleaner
from .constants import SCRAPER_SOURCE_TYPE

_HAS_FTFY = False

try:
    import ftfy  # type: ignore  # noqa: F401

    _HAS_FTFY = True
except ImportError:
    logger.debug(
        "ftfy not installed — encoding fixes disabled. Install with: pip install ftfy"
    )


class ArticleCleaner:
    """Cleans and normalises a single raw article row.

    All processing is pure / side-effect-free.  The class holds no
    per-instance state; instantiate once and call :meth:`preprocess`
    for each row, or use the module-level :func:`preprocess_article`
    shim.
    """

    @staticmethod
    def _fix_encoding(text: str) -> str:
        """Apply ftfy encoding fixes if the library is available.

        Args:
            text: Raw text string that may contain mojibake.

        Returns:
            Fixed text string, or the original if ftfy is not installed.
        """
        try:
            if _HAS_FTFY:
                import ftfy as _ftfy  # type: ignore

                return _ftfy.fix_text(text)
            return text
        except Exception as exc:
            logger.warning("ftfy encoding fix failed: %s", exc)
            return text

    @classmethod
    def preprocess(cls, row: pd.Series) -> dict:  # type: ignore[type-arg]
        """Transform a raw article row into a cleaned dict for LLM stages.

        Args:
            row: Raw DataFrame row containing at minimum ``article_content``
                and ``article_title`` fields.

        Returns:
            Dict with normalised fields including ``classifier_input``,
            ``language``, ``is_empty``, ``is_very_short``, and
            ``is_non_english``.
        """
        try:
            batch_id = row.get("batch_id")
            scraper_id = row.get("scraper_id")
            content_hash = row.get("content_hash")
            source_url = row.get("source_url")
            article_url = row.get("article_url")
            article_published_date = row.get("article_published_date")
            institution_type = row.get("institution_type")

            raw_content = str(row.get("article_content", "") or "")
            raw_title = str(row.get("article_title", "") or "")

            raw_content = cls._fix_encoding(raw_content)
            raw_title = cls._fix_encoding(raw_title)

            raw_content = html.unescape(raw_content)
            raw_title = html.unescape(raw_title)

            body = TextCleaner.clean_body(raw_content, scraper_id)
            detected_lang = LanguageDetector().detect(body)
            source_type = SCRAPER_SOURCE_TYPE.get(
                int(scraper_id) if pd.notna(scraper_id) else -1,
                "unknown",
            )
            article_id = hashlib.sha256(str(article_url or "").encode()).hexdigest()[
                :16
            ]

            return {
                "article_id": article_id,
                "batch_id": batch_id,
                "scraper_id": scraper_id,
                "content_hash": content_hash,
                "source_url": source_url,
                "article_url": article_url,
                "article_title": raw_title,
                "article_published_date": article_published_date,
                "institution_type": institution_type,
                "source_type": source_type,
                "classifier_input": f"{raw_title}\n\n{body}",
                "language": detected_lang,
                "is_empty": len(body) == 0,
                "is_very_short": len(body) < 100,
                "is_non_english": detected_lang != "en",
            }
        except Exception as exc:
            logger.error("preprocess failed for row: %s", exc)
            raise
