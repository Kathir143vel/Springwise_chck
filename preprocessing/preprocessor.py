"""preprocessing/preprocessor.py — Main entry point for preprocessing."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from loguru import logger as log

from config import ensure_dirs, settings
from utils.checkpoint import CheckpointManager

from .cleaner import ArticleCleaner
from .eda import EdaReporter


class Preprocessor:
    """Orchestrates the full preprocessing stage of the pipeline.

    Applies per-article cleaning, optional EDA, language and empty-body
    filtering, and persists the result to a checkpoint.
    """

    def run(
        self,
        df: pd.DataFrame,
        *,
        run_eda_report: bool = True,
        drop_non_english: bool = True,
        drop_empty: bool = True,
        output_path: Path | None = None,
    ) -> pd.DataFrame:
        """Execute the preprocessing stage.

        Args:
            df: Raw article DataFrame.
            run_eda_report: Whether to produce EDA plots before cleaning.
            drop_non_english: Whether to drop non-English articles.
            drop_empty: Whether to drop articles with empty body after cleaning.
            output_path: Override the default checkpoint path from settings.

        Returns:
            Cleaned, filtered article DataFrame.

        Raises:
            Exception: On any unrecoverable processing error.
        """
        try:
            ensure_dirs(settings)
            out_path = output_path or settings.paths.checkpoint_preprocessing

            log.info("preprocessing started — %d raw articles", len(df))
            t0 = time.time()

            reporter = EdaReporter(settings.paths.output_dir)

            if run_eda_report:
                reporter.run(df)

            records = [ArticleCleaner.preprocess(row) for _, row in df.iterrows()]
            clean_df = pd.DataFrame(records)

            reporter.analyse_preprocessed(clean_df)

            before = len(clean_df)

            if drop_non_english:
                clean_df = clean_df[~clean_df["is_non_english"]].reset_index(drop=True)
                dropped = before - len(clean_df)
                if dropped:
                    log.info("Dropped %d non-English articles", dropped)
                before = len(clean_df)

            if drop_empty:
                clean_df = clean_df[~clean_df["is_empty"]].reset_index(drop=True)
                dropped = before - len(clean_df)
                if dropped:
                    log.info("Dropped %d empty-body articles", dropped)

            CheckpointManager.save_checkpoint(clean_df, out_path)
            CheckpointManager.save_excel(clean_df, settings.paths.excel_preprocessing)

            elapsed = time.time() - t0
            print("─" * 60)
            elapsed_min = elapsed / 60
            print(
                f"  preprocessing complete : "
                f"{len(clean_df):,} articles in {elapsed_min:.1f}m"
            )
            print(f"  Checkpoint   : {out_path}")
            print(f"  Excel        : {settings.paths.excel_preprocessing}")
            print("─" * 60)

            log.info("preprocessing done — %d articles -> %s", len(clean_df), out_path)
            return clean_df
        except Exception as exc:
            log.error("Preprocessing stage failed: %s", exc)
            raise
