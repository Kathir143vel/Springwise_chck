"""utils/checkpoint.py — Excel checkpoint helpers for pipeline stage outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger as log


class CheckpointManager:
    """Provides helpers for saving, loading, and resuming pipeline checkpoints.

    All methods are static; this class is a logical namespace rather than
    a stateful object.
    """

    # ------------------------------------------------------------------
    # Internal serialisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _excel_serialise(value: object) -> object:
        """Coerce a value to an Excel-safe scalar.

        openpyxl cannot write Python lists or dicts to cells; this converts
        them to strings so ``to_excel`` never raises a TypeError.
        """
        try:
            if isinstance(value, list):
                return ", ".join(str(v) for v in value)
            if isinstance(value, dict):
                return str(value)
            return value
        except Exception as exc:
            log.warning("Excel serialisation failed for value '{}': {}", value, exc)
            return str(value)

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    @classmethod
    def save_excel(cls, df: pd.DataFrame, path: str | Path) -> None:
        """Write *df* to an Excel file, falling back to CSV on failure.

        Object-typed columns are coerced to Excel-safe scalars inline so
        a separate serialisation step is not required.
        """
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            out = df.copy()
            for col in out.columns:
                if out[col].dtype == object:
                    out[col] = out[col].apply(cls._excel_serialise)
            out.to_excel(path, index=False)
            log.debug("Excel saved ({} rows) -> {}", len(df), path)
        except Exception as exc:
            log.warning("Excel write failed ({}); CSV fallback", exc)
            try:
                csv_path = Path(path).with_suffix(".csv")
                out = df.copy()
                for col in out.columns:
                    if out[col].dtype == object:
                        out[col] = out[col].apply(cls._excel_serialise)
                out.to_csv(csv_path, index=False)
                log.info("CSV fallback written -> {}", csv_path)
            except Exception as csv_exc:
                log.error("CSV fallback also failed: {}", csv_exc)
                raise

    @classmethod
    def save_checkpoint(cls, df: pd.DataFrame, path: str | Path) -> None:
        """Persist *df* as a checkpoint, normalising ``.parquet`` paths to Excel."""
        try:
            path = Path(path)
            if path.suffix.lower() == ".parquet":
                path = path.with_suffix(".xlsx")
            cls.save_excel(df, path)
        except Exception as exc:
            log.error("save_checkpoint failed for path '{}': {}", path, exc)
            raise

    @staticmethod
    def load_checkpoint(path: str | Path) -> pd.DataFrame:
        """Load a checkpoint from Excel or CSV fallback.

        Raises:
            FileNotFoundError: If neither the Excel nor the CSV file exists.
        """
        try:
            path = Path(path)
            if path.suffix.lower() == ".parquet":
                path = path.with_suffix(".xlsx")

            if path.exists():
                log.info("Loading checkpoint from {}", path)
                return pd.read_excel(path)

            csv_path = path.with_suffix(".csv")
            if csv_path.exists():
                log.warning("Excel not found; loading CSV fallback {}", csv_path)
                return pd.read_csv(csv_path)

            raise FileNotFoundError(f"No checkpoint found at {path} or {csv_path}")
        except FileNotFoundError:
            raise
        except Exception as exc:
            log.error("load_checkpoint failed for path '{}': {}", path, exc)
            raise

    # ------------------------------------------------------------------
    # Resume helpers
    # ------------------------------------------------------------------

    @staticmethod
    def unprocessed_mask(
        df: pd.DataFrame,
        done_col: str,
        error_col: str | None = None,
    ) -> "pd.Series[bool]":
        """Return a boolean mask of rows not yet successfully processed.

        A row is considered unprocessed when *done_col* is null or empty.
        When *error_col* is provided, rows with a non-empty error value are
        also included so they are retried on the next run.

        Args:
            df: Pipeline DataFrame.
            done_col: Column whose null/empty state marks incomplete rows.
            error_col: Optional error column; non-empty rows are retried.

        Returns:
            Boolean Series; ``True`` where the row needs processing.
        """
        try:
            if done_col not in df.columns:
                return pd.Series([True] * len(df), index=df.index)

            not_done = df[done_col].isna() | (df[done_col] == "")

            if error_col and error_col in df.columns:
                errored = df[error_col].notna() & (df[error_col] != "")
                return not_done | errored

            return not_done
        except Exception as exc:
            log.error("unprocessed_mask failed: {}", exc)
            raise

    @staticmethod
    def already_processed(df: pd.DataFrame, id_col: str = "article_id") -> set[str]:
        """Return the set of already-processed article IDs."""
        try:
            if id_col not in df.columns:
                return set()
            return set(df[id_col].dropna().astype(str))
        except Exception as exc:
            log.error("already_processed failed: {}", exc)
            raise

    @staticmethod
    def merge_results(
        original: pd.DataFrame,
        results: list[dict[str, Any]],
        output_cols: list[str],
    ) -> pd.DataFrame:
        """Merge a list of per-row result dicts into the original DataFrame."""
        try:
            result_df = original.copy()
            for col in output_cols:
                result_df[col] = [r.get(col) for r in results]
            return result_df
        except Exception as exc:
            log.error("merge_results failed: {}", exc)
            raise
