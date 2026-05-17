"""preprocessing/_language.py — Language detection helper for preprocessing."""

from __future__ import annotations

from loguru import logger

_HAS_LANGDETECT = False

try:
    from langdetect import DetectorFactory  # type: ignore
    from langdetect import LangDetectException, detect_langs

    DetectorFactory.seed = 0
    _HAS_LANGDETECT = True
except ImportError:
    logger.warning(
        "langdetect not installed — all articles will be treated as English. "
        "Install with: pip install langdetect"
    )


class LanguageDetector:
    """Detects the natural language of a text snippet.

    Falls back to ``"en"`` when the ``langdetect`` library is not
    installed or when the snippet is too short to classify reliably.
    """

    def __init__(
        self,
        min_chars: int = 50,
        confidence: float = 0.80,
    ) -> None:
        """Initialise the detector with quality thresholds.

        Args:
            min_chars: Minimum character count before attempting detection.
            confidence: Minimum probability required to accept the top result.
        """
        self._min_chars = min_chars
        self._confidence = confidence

    def detect(self, text: str) -> str:
        """Detect the language of *text*.

        Args:
            text: Article body or other free text.

        Returns:
            ISO 639-1 language code, e.g. ``"en"``, ``"fr"``.
            Returns ``"en"`` when detection is unavailable or uncertain.
        """
        if not _HAS_LANGDETECT:
            return "en"
        if not isinstance(text, str) or len(text.strip()) < self._min_chars:
            return "en"

        try:
            langs = detect_langs(text[:1000])
            top = langs[0]
            if top.prob >= self._confidence:
                return top.lang
            if any(lang.lang == "en" for lang in langs):
                return "en"
            return top.lang
        except LangDetectException as exc:
            logger.warning("Language detection failed: %s", exc)
            return "en"
        except Exception as exc:
            logger.error("Unexpected error in language detection: %s", exc)
            return "en"
