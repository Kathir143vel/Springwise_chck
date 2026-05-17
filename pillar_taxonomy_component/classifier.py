"""pillar_taxonomy_component/classifier.py — Pillar classification entry point.

Pipeline position::

    quality_check -> pillar_classifier (this module)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger as log

from artifacts.loader import PillarTag, TaxonomyLoader
from config import ensure_dirs, settings
from llm_component.schemas import ClassificationResponse
from utils.checkpoint import CheckpointManager
from utils.client import LlmClientFactory
from utils.opik_setup import OpikManager

from ._helpers import PILLAR_OUTPUT_COLS, PillarRowProcessor


class PillarClassifier:
    """Classifies articles into sustainability pillars and sub-pillars."""

    def run(
        self,
        df: pd.DataFrame,
        *,
        pillars: list[PillarTag] | None = None,
        output_path: Path | None = None,
    ) -> pd.DataFrame:
        """Execute the pillar classification stage.

        Args:
            df: Input DataFrame containing a ``qc_is_winner`` boolean column.
            pillars: Pre-loaded pillar taxonomy. Loaded from settings if None.
            output_path: Override the default checkpoint path from settings.

        Returns:
            DataFrame with pillar classification columns populated for all
            QC-winning rows.
        """
        try:
            ensure_dirs(settings)
            out_path = output_path or settings.paths.checkpoint_pillar

            if pillars is None:
                pillars = TaxonomyLoader.load_pillar_taxonomy(
                    settings.paths.pillar_taxonomy_path
                )

            permitted_sub, permitted_pillars = PillarRowProcessor.build_permitted_sets(
                pillars
            )
            n_sub = sum(len(p.sub_pillars) for p in pillars)

            if "qc_is_winner" in df.columns:
                winner_mask = (
                    df["qc_is_winner"].astype(str).str.lower().isin(["true", "1"])
                )
                gate_label = "qc_is_winner"
            elif "is_innovation" in df.columns:
                winner_mask = (
                    df["is_innovation"].astype(str).str.lower().isin(["true", "1"])
                )
                gate_label = "is_innovation (qc_is_winner not present)"
                log.warning(
                    "pillar_classifier · qc_is_winner not found"
                    " — falling back to is_innovation"
                )
            else:
                winner_mask = pd.Series([True] * len(df), index=df.index)
                gate_label = "no filter (all rows)"

            work_df = df[winner_mask].reset_index(drop=True)
            log.info(
                "pillar_classifier · gate='{}' -> {} articles to classify",
                gate_label,
                len(work_df),
            )

            chain = LlmClientFactory.build_structured_client(
                ClassificationResponse,
                method="function_calling",
            )

            print("=" * 60)
            print("  Stage        : Pillar Taxonomy Component")
            print(f"  Model        : {settings.model.name}")
            print(f"  Gate         : {gate_label}")
            print(f"  Pillars      : {len(pillars)}")
            print(f"  Sub-pillars  : {n_sub}")
            print(f"  Articles     : {len(work_df):,}")
            print(f"  Max chars    : {settings.text.max_body_chars:,}")
            print("=" * 60)

            tracer = OpikManager.tracer()
            _span = None
            if tracer is not None:
                try:
                    _span = tracer.start_span(
                        name="pillar_taxonomy_component",
                        metadata={
                            "stage": "pillar_taxonomy_component",
                            "model": settings.model.name,
                            "gate": gate_label,
                            "articles": len(work_df),
                        },
                    )
                except Exception as span_exc:
                    log.warning(
                        "pillar_classifier · failed to start Opik span: {}",
                        span_exc,
                    )

            results: list[dict[str, Any]] = []
            t0 = time.time()
            n_classified = n_not_found = n_error = n_truncated = 0

            try:
                for pos, (idx, row) in enumerate(work_df.iterrows()):
                    rec = PillarRowProcessor.process_row(
                        chain,
                        row,
                        int(idx),
                        pillars,
                        permitted_sub,
                        permitted_pillars,
                    )

                    if "[truncated]" in rec.get("reason", ""):
                        n_truncated += 1

                    results.append(rec)

                    if rec["pillar_error"]:
                        n_error += 1
                    elif rec["pillar"]:
                        n_classified += 1
                    else:
                        n_not_found += 1

                    time.sleep(settings.retry.inter_call_delay)

                    batch_done = (pos + 1) % settings.batch_size == 0
                    is_last = (pos + 1) == len(work_df)
                    if batch_done or is_last:
                        elapsed = time.time() - t0
                        log.info(
                            "[{}/{}] classified={} not_found={}"
                            " err={} truncated={} | {:.1f}m",
                            pos + 1,
                            len(work_df),
                            n_classified,
                            n_not_found,
                            n_error,
                            n_truncated,
                            elapsed / 60,
                        )
                        cp = CheckpointManager.merge_results(
                            work_df.iloc[: pos + 1], results, PILLAR_OUTPUT_COLS
                        )
                        CheckpointManager.save_checkpoint(cp, out_path)
                        CheckpointManager.save_excel(cp, settings.paths.excel_pillar)
            finally:
                if _span is not None:
                    try:
                        _span.end(
                            metadata={
                                "n_classified": n_classified,
                                "n_not_found": n_not_found,
                                "n_error": n_error,
                                "n_truncated": n_truncated,
                            }
                        )
                    except Exception as end_exc:
                        log.warning(
                            "pillar_classifier · Opik span.end() failed: {}",
                            end_exc,
                        )

            result_df = CheckpointManager.merge_results(
                work_df, results, PILLAR_OUTPUT_COLS
            )
            CheckpointManager.save_checkpoint(result_df, out_path)
            CheckpointManager.save_excel(result_df, settings.paths.excel_pillar)

            print("─" * 60)
            print(f"  Classified   : {n_classified:,}")
            print(f"  No pillar    : {n_not_found:,}")
            print(f"  Errors       : {n_error:,}")
            print(f"  Truncated    : {n_truncated:,}")
            print(f"  Excel        : {settings.paths.excel_pillar}")
            print("─" * 60)

            log.info(
                "pillar_taxonomy_component · done — {} classified -> {}",
                n_classified,
                out_path,
            )
            return result_df
        except Exception as exc:
            log.error("Pillar classification stage failed: {}", exc)
            raise
