"""preprocessing/_patterns.py — Compiled regular expressions used by preprocessing."""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

INLINE_PUB_SENTENCE_RE: re.Pattern[str] = re.compile(
    r"###\s*The\s+(?:article|paper|study|findings|work),?"
    r"[\u201c\u201d\"]{0,1}([^\u201d\"\n]+)[\u201c\u201d\"]{0,1},?\s*"
    r"(?:was|were|will be)\s+published\s+in\s+"
    r"([^.]+?)\s+"
    r"(?:at\s+)?(?:DOI:\s*)?"
    r"(https?://doi\.org/\S+)",
    re.IGNORECASE,
)

CONFLICT_DECL_RE: re.Pattern[str] = re.compile(
    r"Declaration of competing interest\s+.+?(?=###|\Z)",
    re.IGNORECASE | re.DOTALL,
)

LONE_HASH_RE: re.Pattern[str] = re.compile(r"###\s*$", re.MULTILINE)

FILENAME_CAPTION_RE: re.Pattern[str] = re.compile(
    r"(?:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    r"|[0-9a-f]{32,}"
    r"|\S+)"
    r"\.(?:jpg|jpeg|png|gif|svg|webp)"
    r"[^\n]{0,300}",
    re.IGNORECASE,
)

FIGURE_LABEL_BLOB_RE: re.Pattern[str] = re.compile(
    r"\S+\.(?:png|jpg|jpeg|gif|svg|webp)\s+" r"Fig(?:ure)?\.?\s*\d+\b" r"[^.]{0,300}\.",
    re.IGNORECASE | re.DOTALL,
)

HTML_TAG_RE: re.Pattern[str] = re.compile(r"<[^>]+>")
MARKDOWN_LINK_RE: re.Pattern[str] = re.compile(r"\[([^\]]*)\]\((?:mailto:)?[^)]+\)")
EMPTY_PARENS_RE: re.Pattern[str] = re.compile(r"\(\s*\)")
UUID_RE: re.Pattern[str] = re.compile(
    r"(?<![/=])\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}" r"-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
HEX_RE: re.Pattern[str] = re.compile(r"(?<![/=])\b[0-9a-f]{16,}\b", re.IGNORECASE)
FILE_RE: re.Pattern[str] = re.compile(
    r"\b\S+\.(?:jpg|jpeg|png|gif|svg|webp|mp4|zip)\b",
    re.IGNORECASE,
)
EMOJI_RE: re.Pattern[str] = re.compile("[\U00010000-\U0010ffff]", flags=re.UNICODE)
MULTI_SP_RE: re.Pattern[str] = re.compile(r" {2,}")
MULTI_NL_RE: re.Pattern[str] = re.compile(r"\n{3,}")


class Patterns:
    """Namespace alias — all patterns are available at module level.

    Import directly from the module rather than via this class.
    """

    INLINE_PUB_SENTENCE_RE = INLINE_PUB_SENTENCE_RE
    CONFLICT_DECL_RE = CONFLICT_DECL_RE
    LONE_HASH_RE = LONE_HASH_RE
    FILENAME_CAPTION_RE = FILENAME_CAPTION_RE
    FIGURE_LABEL_BLOB_RE = FIGURE_LABEL_BLOB_RE
    HTML_TAG_RE = HTML_TAG_RE
    MARKDOWN_LINK_RE = MARKDOWN_LINK_RE
    EMPTY_PARENS_RE = EMPTY_PARENS_RE
    UUID_RE = UUID_RE
    HEX_RE = HEX_RE
    FILE_RE = FILE_RE
    EMOJI_RE = EMOJI_RE
    MULTI_SP_RE = MULTI_SP_RE
    MULTI_NL_RE = MULTI_NL_RE

    @classmethod
    def get(cls, name: str) -> re.Pattern[str]:
        """Return a compiled pattern by attribute name.

        Args:
            name: Attribute name of the pattern to retrieve.

        Returns:
            The compiled ``re.Pattern`` object.

        Raises:
            AttributeError: If no pattern with the given name exists.
        """
        try:
            return getattr(cls, name)
        except AttributeError as exc:
            logger.error("Pattern '%s' not found in Patterns namespace: %s", name, exc)
            raise
