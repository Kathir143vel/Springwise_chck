"""innovation_classifier/classifier.py — Innovation classifier entry point."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from loguru import logger as log

from config import ensure_dirs, settings
from llm_component.schemas import InnovationVerdict
from utils.checkpoint import CheckpointManager
from utils.client import LlmClientFactory
from utils.opik_setup import OpikManager

from ._helpers import INNOV_OUTPUT_COLS, InnovationRowProcessor
from .prompts import INNOVATION_PROMPT


class InnovationClassifier:
    """Classifies each article as an innovation or not using an LLM chain.

    Resumes automatically — rows where ``is_innovation`` is already set are
    skipped. Errored rows (``innov_error`` non-empty) are retried on the
    next run.
    """

    def run(
        self,
        df: pd.DataFrame,
        *,
        session_limit: int | None = None,
        output_path: Path | None = None,
    ) -> pd.DataFrame:
        """Execute the innovation classification stage.

        Args:
            df: Input DataFrame (preprocessed output).
            session_limit: Maximum rows to process in this session.
            output_path: Override the default checkpoint path from settings.

        Returns:
            DataFrame with ``is_innovation``, ``innov_reasoning``, and
            ``innov_error`` columns populated.
        """
        try:
            ensure_dirs(settings)
            out_path = output_path or settings.paths.checkpoint_innovation

            result_df = df.copy()
            for col in INNOV_OUTPUT_COLS:
                if col not in result_df.columns:
                    result_df[col] = pd.Series(dtype=object)

            mask = CheckpointManager.unprocessed_mask(
                result_df, done_col="is_innovation", error_col="innov_error"
            )
            work_df = result_df[mask]

            if session_limit is not None:
                work_df = work_df.head(session_limit)

            print("=" * 60)
            print("  Stage          : Innovation Classifier")
            print(f"  Model          : {settings.model.name}")
            print(f"  Total rows     : {len(result_df):,}")
            print(f"  Unprocessed    : {mask.sum():,}")
            print(f"  This session   : {len(work_df):,}")
            print("=" * 60)

            if work_df.empty:
                log.info(
                    "innovation_classifier · all rows already classified"
                    " — nothing to do"
                )
                return result_df

            chain = INNOVATION_PROMPT | LlmClientFactory.build_structured_client(
                InnovationVerdict,
                method="function_calling",
            )

            tracer = OpikManager.tracer()
            _span = None
            if tracer is not None:
                try:
                    _span = tracer.start_span(
                        name="innovation_classifier",
                        metadata={
                            "stage": "innovation_classifier",
                            "model": settings.model.name,
                            "total_rows": len(result_df),
                            "session_rows": len(work_df),
                        },
                    )
                except Exception as span_exc:
                    log.warning(
                        "innovation_classifier · failed to start Opik span: {}",
                        span_exc,
                    )

            t0 = time.time()
            n_innovation = n_not_innovation = n_error = 0

            try:
                for pos, (original_idx, row) in enumerate(work_df.iterrows()):
                    rec = InnovationRowProcessor.process_row(
                        chain, row, int(original_idx)
                    )

                    for col in INNOV_OUTPUT_COLS:
                        result_df.at[original_idx, col] = rec[col]

                    if rec["innov_error"]:
                        result_df.at[original_idx, "is_innovation"] = ""
                        n_error += 1
                    elif rec["is_innovation"]:
                        n_innovation += 1
                    else:
                        n_not_innovation += 1

                    time.sleep(settings.retry.inter_call_delay)

                    batch_done = (pos + 1) % settings.batch_size == 0
                    is_last = (pos + 1) == len(work_df)
                    if batch_done or is_last:
                        elapsed = time.time() - t0
                        log.info(
                            "[{}/{}] innovation={} not={} err={} | {:.1f}m",
                            pos + 1,
                            len(work_df),
                            n_innovation,
                            n_not_innovation,
                            n_error,
                            elapsed / 60,
                        )
                        CheckpointManager.save_checkpoint(result_df, out_path)
                        CheckpointManager.save_excel(
                            result_df, settings.paths.excel_innovation
                        )
            finally:
                if _span is not None:
                    try:
                        _span.end(
                            metadata={
                                "n_innovation": n_innovation,
                                "n_not_innovation": n_not_innovation,
                                "n_error": n_error,
                            }
                        )
                    except Exception as end_exc:
                        log.warning(
                            "innovation_classifier · Opik span.end() failed: {}",
                            end_exc,
                        )

            print("─" * 60)
            print(f"  Innovation     : {n_innovation:,}")
            print(f"  Not innovation : {n_not_innovation:,}")
            print(f"  Errors         : {n_error:,}")
            print(f"  Excel          : {settings.paths.excel_innovation}")
            print("─" * 60)

            log.info(
                "innovation_classifier · done — {} innovations -> {}",
                n_innovation,
                out_path,
            )
            return result_df
        except Exception as exc:
            log.error("Innovation classifier stage failed: {}", exc)
            raise
