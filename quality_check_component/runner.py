"""runner.py — One-shot runner for the quality-check stage."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from quality_check_component import QualityChecker
from utils.logging_setup import LoggingConfigurator

load_dotenv()

_LOG_FILE = Path("logs/quality_check.log")
LoggingConfigurator.configure(log_level="INFO", log_file=_LOG_FILE)
logger = logging.getLogger(__name__)


class QualityCheckStageRunner:
    """Standalone runner that executes the quality-check stage."""

    _CHECKPOINT_PATH: str = "data/intermediate/innovation_filtered.xlsx"

    def run(self, session_limit: int | None = None) -> pd.DataFrame:
        """Load the innovation checkpoint and run quality checking.

        Args:
            session_limit: Maximum number of rows to process this session.
                ``None`` means process all unprocessed rows.

        Returns:
            Quality-checked DataFrame written to data/intermediate/quality_checked.xlsx.
            Only rows where ``qc_is_winner == True`` proceed to downstream stages.

        Raises:
            FileNotFoundError: If the checkpoint spreadsheet is missing.
            Exception: On any unexpected processing failure.
        """
        try:
            df = pd.read_excel(self._CHECKPOINT_PATH)
            return QualityChecker().run(df, session_limit=session_limit)
        except FileNotFoundError as exc:
            logger.error("Checkpoint not found: %s", exc)
            raise
        except Exception as exc:
            logger.error("Quality-check stage runner failed: %s", exc)
            raise


if __name__ == "__main__":
    QualityCheckStageRunner().run()
