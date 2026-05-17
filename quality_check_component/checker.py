"""quality_check_component/checker.py — Quality-check component entry point.

Pipeline position::

    preprocessing
      -> innovation_filter
        -> quality_check          <- this module
          -> pillar_classifier    (only rows where qc_is_winner == True)
          -> technology_tagger    (only rows where qc_is_winner == True)

Column contract written by this stage::

    qc_assigned_pillars  -- pipe-joined pillar string or REJECTED sentinel
    qc_passed_signals    -- pipe-joined QC signal string or REJECTED sentinel
    qc_is_winner         -- bool: True only when both pillar + signal gates pass
    qc_reasoning         -- one-sentence verbatim evidence from the LLM
    qc_error             -- non-empty string on processing failure, else ""
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from loguru import logger as log

from config import ensure_dirs, settings
from llm_component.schemas import QCValidation
from utils.checkpoint import CheckpointManager
from utils.client import LlmClientFactory
from utils.opik_setup import OpikManager

from ._helpers import QC_OUTPUT_COLS, QCRowProcessor
from .prompts import QC_PROMPT


class QualityChecker:
    """Quality-checks innovation articles through a dual pillar + signal gate."""

    def run(
        self,
        df: pd.DataFrame,
        *,
        session_limit: int | None = None,
        output_path: Path | None = None,
    ) -> pd.DataFrame:
        """Execute the quality-check stage on an innovation-filtered DataFrame.

        Args:
            df: Input DataFrame — typically the InnovationClassifier output.
            session_limit: Maximum rows to process in this session.
            output_path: Override the default checkpoint path from settings.

        Returns:
            DataFrame with all QC_OUTPUT_COLS columns populated for every
            row that was processed.
        """
        try:
            ensure_dirs(settings)
            out_path = output_path or settings.paths.checkpoint_quality_check

            result_df = df.copy()
            for col in QC_OUTPUT_COLS:
                if col not in result_df.columns:
                    result_df[col] = pd.Series(dtype=object)

            if "is_innovation" in result_df.columns:
                innov_mask = (
                    result_df["is_innovation"]
                    .astype(str)
                    .str.lower()
                    .isin(["true", "1"])
                )
            else:
                innov_mask = pd.Series([True] * len(result_df), index=result_df.index)

            unprocessed = CheckpointManager.unprocessed_mask(
                result_df, done_col="qc_is_winner", error_col="qc_error"
            )
            work_df = result_df[innov_mask & unprocessed]

            if session_limit is not None:
                work_df = work_df.head(session_limit)

            print("=" * 60)
            print("  Stage          : Quality Check Component")
            print(f"  Model          : {settings.model.name}")
            print(f"  Total rows     : {len(result_df):,}")
            print(f"  Innovations    : {innov_mask.sum():,}")
            print(f"  Unprocessed    : {unprocessed.sum():,}")
            print(f"  This session   : {len(work_df):,}")
            print("=" * 60)

            if work_df.empty:
                log.info(
                    "quality_check_component · all rows already checked"
                    " — nothing to do"
                )
                return result_df

            chain = QC_PROMPT | LlmClientFactory.build_structured_client(
                QCValidation,
                method="function_calling",
            )

            tracer = OpikManager.tracer()
            _span = None
            if tracer is not None:
                try:
                    _span = tracer.start_span(
                        name="quality_check_component",
                        metadata={
                            "stage": "quality_check_component",
                            "model": settings.model.name,
                            "total_rows": len(result_df),
                            "session_rows": len(work_df),
                        },
                    )
                except Exception as span_exc:
                    log.warning(
                        "quality_check · failed to start Opik span: {}",
                        span_exc,
                    )

            t0 = time.time()
            n_winner = n_rejected = n_error = 0

            try:
                for pos, (original_idx, row) in enumerate(work_df.iterrows()):
                    rec = QCRowProcessor.process_row(chain, row, int(original_idx))

                    for col in QC_OUTPUT_COLS:
                        result_df.at[original_idx, col] = rec[col]

                    if rec["qc_error"]:
                        result_df.at[original_idx, "qc_is_winner"] = ""
                        n_error += 1
                    elif rec["qc_is_winner"]:
                        n_winner += 1
                    else:
                        n_rejected += 1

                    time.sleep(settings.retry.inter_call_delay)

                    batch_done = (pos + 1) % settings.batch_size == 0
                    is_last = (pos + 1) == len(work_df)
                    if batch_done or is_last:
                        elapsed = time.time() - t0
                        log.info(
                            "[{}/{}] winner={} rejected={} err={} | {:.1f}m",
                            pos + 1,
                            len(work_df),
                            n_winner,
                            n_rejected,
                            n_error,
                            elapsed / 60,
                        )
                        CheckpointManager.save_checkpoint(result_df, out_path)
                        CheckpointManager.save_excel(
                            result_df, settings.paths.excel_quality_check
                        )
            finally:
                if _span is not None:
                    try:
                        _span.end(
                            metadata={
                                "n_winner": n_winner,
                                "n_rejected": n_rejected,
                                "n_error": n_error,
                            }
                        )
                    except Exception as end_exc:
                        log.warning(
                            "quality_check · Opik span.end() failed: {}",
                            end_exc,
                        )

            print("─" * 60)
            print(f"  True winners   : {n_winner:,}")
            print(f"  Rejected       : {n_rejected:,}")
            print(f"  Errors         : {n_error:,}")
            print(f"  Excel          : {settings.paths.excel_quality_check}")
            print("─" * 60)

            log.info(
                "quality_check_component · done — {} winners -> {}",
                n_winner,
                out_path,
            )
            return result_df
        except Exception as exc:
            log.error("Quality check stage failed: {}", exc)
            raise
