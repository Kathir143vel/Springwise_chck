"""runner.py — One-shot runner for the preprocessing stage."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from preprocessing import Preprocessor
from utils.logging_setup import LoggingConfigurator

load_dotenv()

_LOG_FILE = Path("logs/preprocessing.log")
LoggingConfigurator.configure(log_level="INFO", log_file=_LOG_FILE)
logger = logging.getLogger(__name__)


class PreprocessingStageRunner:
    """Standalone runner that executes the preprocessing stage."""

    def run(self, input_path: str | Path, *, run_eda: bool = True) -> pd.DataFrame:
        """Load raw input and run preprocessing.

        Args:
            input_path: Path to the raw input Excel (.xlsx) file.
            run_eda: Whether to produce EDA report and plots.

        Returns:
            Preprocessed DataFrame written to data/intermediate/preprocessed.xlsx.

        Raises:
            FileNotFoundError: If the input file is missing.
            Exception: On any unexpected processing failure.
        """
        try:
            df = pd.read_excel(input_path)
            return Preprocessor().run(df, run_eda_report=run_eda)
        except FileNotFoundError as exc:
            logger.error("Input file not found: %s", exc)
            raise
        except Exception as exc:
            logger.error("Preprocessing stage runner failed: %s", exc)
            raise


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/articles.xlsx"
    PreprocessingStageRunner().run(path)
