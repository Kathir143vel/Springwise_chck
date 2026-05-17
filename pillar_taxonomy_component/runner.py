"""runner.py — One-shot runner for the pillar-taxonomy stage."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from pillar_taxonomy_component import PillarClassifier
from utils.logging_setup import LoggingConfigurator

load_dotenv()

_LOG_FILE = Path("logs/pillar_taxonomy.log")
LoggingConfigurator.configure(log_level="INFO", log_file=_LOG_FILE)
logger = logging.getLogger(__name__)


class PillarStageRunner:
    """Standalone runner that executes the pillar-taxonomy stage."""

    _CHECKPOINT_PATH: str = "data/intermediate/quality_checked.xlsx"

    def run(self) -> pd.DataFrame:
        """Load the quality-check checkpoint and run pillar classification.

        Returns:
            Pillar-classified DataFrame written to
            data/intermediate/pillar_classified.xlsx.

        Raises:
            FileNotFoundError: If the checkpoint spreadsheet is missing.
            Exception: On any unexpected processing failure.
        """
        try:
            df = pd.read_excel(self._CHECKPOINT_PATH)
            return PillarClassifier().run(df)
        except FileNotFoundError as exc:
            logger.error("Checkpoint not found: %s", exc)
            raise
        except Exception as exc:
            logger.error("Pillar stage runner failed: %s", exc)
            raise


if __name__ == "__main__":
    PillarStageRunner().run()
