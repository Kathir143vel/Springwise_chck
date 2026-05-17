"""preprocessing/constants.py — Static lookup tables for preprocessing."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

SCRAPER_SOURCE_TYPE: dict[int, str] = {
    1: "academic_press_release",
    2: "startup_news",
    4: "newswire",
    7: "academic_press_release",
    23: "academic_press_release",
    38: "academic_press_release",
    39: "newswire",
    71: "newswire",
    72: "newswire",
    104: "academic_press_release",
}

FOOTER_TRIM: dict[int, str] = {
    1: r"(?i)Disclaimer:\s*AAAS and EurekAlert",
    2: r"(?i)FinSMEs\s+\d{1,2}/\d{1,2}/\d{4}\s*$",
    4: (
        r"(?i)(?:About GlobeNewswire"
        r"|\bSafe Harbor(?: Act)?:?\b"
        r"|\bForward-Looking Statements:?\b"
        r"|\bDisclaimers\s*Content and Consumer Information Disclaimer"
        r"|\bAbout Us\s*Towards Packaging).*$"
    ),
    7: r"(?i)(?:About MIT|Media Lab|MIT News Office)",
    23: r"(?i)\bMore information\s*Media Gallery.*$",
    38: (
        r"(?:###|\bSOURCE\b\s+[A-Z]"
        r"|\b[Mm]ediacontact\b"
        r"|\bMedienkontakt\b"
        r"|21 % more press release views).*$"
    ),
    39: (
        r"(?i)(?:###|\bSOURCE\b:?[ ]+[A-Z]"
        r"|\b[Mm]edia [Cc]ontacts?\b"
        r"|\bContact Information\b"
        r"|To View Our Related Report(?:s)?"
        r"|\bemail us here\b"
        r"|Visit us on social media:"
        r"|Legal Disclaimer: EIN Presswire"
        r"|21 % more press release views).*$"
    ),
    71: (
        r"(?:###|\bSOURCE\b:?[ ]+[A-Z]"
        r"|\b[Mm]edia [Cc]ontacts?\b"
        r"|\bContact Information\b"
        r"|\b[Mm]ediacontact\b"
        r"|\bMedienkontakt\b"
        r"|21 % more press release views).*$"
    ),
    72: (
        r"(?i)(?:###|\bSOURCE\b:?[ ]+[A-Z]"
        r"|\b[Mm]edia [Cc]ontacts?\b"
        r"|\bContact Information\b"
        r"|To View Our Related Report(?:s)?"
        r"|\bemail us here\b"
        r"|Visit us on social media:"
        r"|Legal Disclaimer: EIN Presswire"
        r"|21 % more press release views).*$"
    ),
}


class PreprocessingConstants:
    """Namespace alias — SCRAPER_SOURCE_TYPE and FOOTER_TRIM at module level.

    Import directly from the module rather than via this class.
    """

    SCRAPER_SOURCE_TYPE = SCRAPER_SOURCE_TYPE
    FOOTER_TRIM = FOOTER_TRIM

    @classmethod
    def get_source_type(cls, source_id: int) -> str:
        """Return the source type label for a given scraper source ID.

        Args:
            source_id: Integer key identifying the scraper source.

        Returns:
            Source type string, or ``"unknown"`` if the ID is not mapped.
        """
        try:
            return cls.SCRAPER_SOURCE_TYPE[source_id]
        except KeyError as exc:
            logger.error(
                "Source ID %s not found in SCRAPER_SOURCE_TYPE: %s", source_id, exc
            )
            return "unknown"
