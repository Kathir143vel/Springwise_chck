"""preprocessing/_text_utils.py — Text-cleaning utilities for preprocessing."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd
from loguru import logger

from ._patterns import (
    CONFLICT_DECL_RE,
    EMOJI_RE,
    EMPTY_PARENS_RE,
    FIGURE_LABEL_BLOB_RE,
    FILE_RE,
    FILENAME_CAPTION_RE,
    HEX_RE,
    HTML_TAG_RE,
    INLINE_PUB_SENTENCE_RE,
    LONE_HASH_RE,
    MARKDOWN_LINK_RE,
    MULTI_NL_RE,
    MULTI_SP_RE,
    UUID_RE,
)
from .constants import FOOTER_TRIM


class TextCleaner:
    """Applies a deterministic sequence of cleaning steps to raw article text.

    All methods are static or class-level; instantiate once and reuse, or
    call :func:`clean_body` at the module level for convenience.
    """

    @staticmethod
    def _strip_footer(text: str, scraper_id: int | float) -> str:
        """Trim scraper-specific footer boilerplate from article text.

        Args:
            text: Raw article body string.
            scraper_id: Numeric scraper identifier; used to look up the
                appropriate footer pattern in :data:`FOOTER_TRIM`.

        Returns:
            Text with the footer section removed.
        """
        try:
            sid = int(scraper_id) if pd.notna(scraper_id) else -1
            pattern = FOOTER_TRIM.get(sid)
            if pattern:
                match = re.search(pattern, text)
                if match:
                    text = text[: match.start()].strip()
            return text
        except Exception as exc:
            logger.error(
                "Footer stripping failed for scraper_id=%s: %s", scraper_id, exc
            )
            return text

    @staticmethod
    def _strip_press_release_noise(text: str) -> str:
        """Remove press-release artefacts from article text.

        Removes conflict-of-interest declarations, inline publication
        sentences, lone hash markers, filename captions, and figure-label
        blobs.

        Args:
            text: Article body string.

        Returns:
            Cleaned article body string.
        """
        try:
            text = CONFLICT_DECL_RE.sub("", text).strip()
            text = INLINE_PUB_SENTENCE_RE.sub("", text).strip()
            text = LONE_HASH_RE.sub("", text).strip()
            text = FILENAME_CAPTION_RE.sub(" ", text, count=3)
            text = FIGURE_LABEL_BLOB_RE.sub(" ", text)
            return text
        except Exception as exc:
            logger.error("Press-release noise stripping failed: %s", exc)
            return text

    @staticmethod
    def _remove_control_chars(text: str) -> str:
        """Strip Unicode control and formatting characters from *text*.

        Args:
            text: Input string.

        Returns:
            String with category ``Cc`` and ``Cf`` characters removed.
        """
        try:
            return "".join(
                ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf")
            )
        except Exception as exc:
            logger.error("Control character removal failed: %s", exc)
            return text

    @classmethod
    def clean_body(cls, raw_content: str, scraper_id: int | float) -> str:
        """Apply the full cleaning pipeline to a raw article body.

        Steps applied in order:

        1. Footer stripping (scraper-specific).
        2. Press-release noise removal.
        3. Markdown link de-linking.
        4. HTML tag removal.
        5. Empty parentheses removal.
        6. File-name token removal.
        7. UUID removal.
        8. Long hex string removal.
        9. Emoji removal.
        10. Control-character removal.
        11. Consecutive newline collapsing.
        12. Newline -> space normalisation.
        13. Multiple-space collapsing.

        Args:
            raw_content: Raw article body string (possibly HTML/Markdown).
            scraper_id: Numeric scraper identifier for footer lookup.

        Returns:
            Clean, normalised article body string.
        """
        body = raw_content
        body = cls._strip_footer(body, scraper_id)
        body = cls._strip_press_release_noise(body)
        body = MARKDOWN_LINK_RE.sub(r"\1", body)
        body = HTML_TAG_RE.sub(" ", body)
        body = EMPTY_PARENS_RE.sub("", body)
        body = FILE_RE.sub(" ", body)
        body = UUID_RE.sub(" ", body)
        body = HEX_RE.sub(" ", body)
        body = EMOJI_RE.sub(" ", body)
        body = cls._remove_control_chars(body)
        body = MULTI_NL_RE.sub("\n", body)
        body = body.replace("\r", " ").replace("\n", " ")
        body = MULTI_SP_RE.sub(" ", body).strip()
        return body
