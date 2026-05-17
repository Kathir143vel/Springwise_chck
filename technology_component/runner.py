"""runner.py — One-shot runner for the technology-tagging stage."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from technology_component import TechnologyTagger
from utils.logging_setup import LoggingConfigurator

load_dotenv()

_LOG_FILE = Path("logs/technology.log")
LoggingConfigurator.configure(log_level="INFO", log_file=_LOG_FILE)
logger = logging.getLogger(__name__)


class TechnologyStageRunner:
    """Standalone runner that executes the technology-tagging stage."""

    _CHECKPOINT_PATH: str = "data/intermediate/pillar_classified.xlsx"

    def run(self) -> pd.DataFrame:
        """Load the pillar checkpoint and run technology tagging.

        Returns:
            Tech-tagged DataFrame written to data/intermediate/technology_tagged.xlsx.

        Raises:
            FileNotFoundError: If the checkpoint spreadsheet is missing.
            Exception: On any unexpected processing failure.
        """
        try:
            df = pd.read_excel(self._CHECKPOINT_PATH)
            return TechnologyTagger().run(df)
        except FileNotFoundError as exc:
            logger.error("Checkpoint not found: %s", exc)
            raise
        except Exception as exc:
            logger.error("Technology stage runner failed: %s", exc)
            raise


if __name__ == "__main__":
    TechnologyStageRunner().run()
