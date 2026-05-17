"""runner.py — One-shot runner for the innovation-filter stage."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from innovation_classifier import InnovationClassifier
from utils.logging_setup import LoggingConfigurator

load_dotenv()

_LOG_FILE = Path("logs/innovation.log")
LoggingConfigurator.configure(log_level="INFO", log_file=_LOG_FILE)
logger = logging.getLogger(__name__)


class InnovationStageRunner:
    """Standalone runner that executes the innovation-filter stage."""

    _CHECKPOINT_PATH: str = "data/intermediate/preprocessed.xlsx"

    def run(self, session_limit: int | None = None) -> pd.DataFrame:
        """Load the preprocessing checkpoint and run innovation classification.

        Args:
            session_limit: Maximum number of rows to process this session.
                ``None`` means process all unprocessed rows.

        Returns:
            Filtered DataFrame written to data/intermediate/innovation_filtered.xlsx.

        Raises:
            FileNotFoundError: If the checkpoint spreadsheet is missing.
            Exception: On any unexpected processing failure.
        """
        try:
            df = pd.read_excel(self._CHECKPOINT_PATH)
            return InnovationClassifier().run(df, session_limit=session_limit)
        except FileNotFoundError as exc:
            logger.error("Checkpoint not found: %s", exc)
            raise
        except Exception as exc:
            logger.error("Innovation stage runner failed: %s", exc)
            raise


if __name__ == "__main__":
    InnovationStageRunner().run()
