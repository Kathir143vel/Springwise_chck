"""technology_component/tagger.py — Technology tagging component entry point.

Pipeline position::

    pillar_classifier -> technology_tagger (this module)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger as log

from artifacts.loader import TaxonomyLoader
from config import ensure_dirs, settings
from llm_component.schemas import TechTagResponse
from utils.checkpoint import CheckpointManager
from utils.client import LlmClientFactory
from utils.opik_setup import OpikManager

from ._helpers import TECH_OUTPUT_COLS, TechRowProcessor


class TechnologyTagger:
    """Tags articles with technology taxonomy entries using an LLM."""

    def run(
        self,
        df: pd.DataFrame,
        *,
        taxonomy: list[dict[str, Any]] | None = None,
        output_path: Path | None = None,
    ) -> pd.DataFrame:
        """Execute the technology tagging stage.

        Args:
            df: Input DataFrame containing a ``qc_is_winner`` boolean column.
            taxonomy: Pre-loaded technology taxonomy list of dicts.
                Loaded from settings if None.
            output_path: Override the default checkpoint path from settings.

        Returns:
            DataFrame with technology tagging columns populated for all
            QC-winning rows.
        """
        try:
            ensure_dirs(settings)
            out_path = output_path or settings.paths.checkpoint_technology

            if taxonomy is None:
                taxonomy = TaxonomyLoader.load_taxonomy(settings.paths.taxonomy_path)

            permitted = TaxonomyLoader.get_permitted_names(taxonomy)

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
                    "technology_tagger · qc_is_winner not found"
                    " — falling back to is_innovation"
                )
            else:
                winner_mask = pd.Series([True] * len(df), index=df.index)
                gate_label = "no filter (all rows)"

            work_df = df[winner_mask].reset_index(drop=True)
            log.info(
                "technology_tagger · gate='{}' -> {} articles to tag",
                gate_label,
                len(work_df),
            )

            chain = LlmClientFactory.build_structured_client(
                TechTagResponse,
                method="function_calling",
            )

            print("=" * 60)
            print("  Stage        : Technology Component")
            print(f"  Model        : {settings.model.name}")
            print(f"  Provider     : {settings.model.provider}")
            print(f"  Gate         : {gate_label}")
            print(f"  Tags loaded  : {len(taxonomy)}")
            print(f"  Articles     : {len(work_df):,}")
            print(f"  Max chars    : {settings.text.max_body_chars:,}")
            print(f"  Max tokens   : {settings.model.max_tokens:,}")
            print(f"  Batch size   : {settings.batch_size}")
            print(f"  Call delay   : {settings.retry.inter_call_delay}s")
            print("=" * 60)

            tracer = OpikManager.tracer()
            _span = None
            if tracer is not None:
                try:
                    _span = tracer.start_span(
                        name="technology_component",
                        metadata={
                            "stage": "technology_component",
                            "model": settings.model.name,
                            "gate": gate_label,
                            "articles": len(work_df),
                            "taxonomy_tags": len(taxonomy),
                        },
                    )
                except Exception as span_exc:
                    log.warning(
                        "technology_tagger · failed to start Opik span: {}",
                        span_exc,
                    )

            results: list[dict[str, Any]] = []
            t0 = time.time()
            n_tagged = n_not_found = n_error = n_truncated = 0

            try:
                for pos, (idx, row) in enumerate(work_df.iterrows()):
                    rec = TechRowProcessor.process_row(
                        chain, row, int(idx), taxonomy, permitted
                    )

                    if "[truncated]" in rec.get("tech_reasoning", ""):
                        n_truncated += 1

                    results.append(rec)

                    if rec["tech_error"]:
                        n_error += 1
                    elif rec["tech_not_found"]:
                        n_not_found += 1
                    else:
                        n_tagged += 1

                    time.sleep(settings.retry.inter_call_delay)

                    batch_done = (pos + 1) % settings.batch_size == 0
                    is_last = (pos + 1) == len(work_df)
                    if batch_done or is_last:
                        elapsed = time.time() - t0
                        log.info(
                            "[{}/{}] tagged={} not_found={}"
                            " err={} truncated={} | {:.1f}m",
                            pos + 1,
                            len(work_df),
                            n_tagged,
                            n_not_found,
                            n_error,
                            n_truncated,
                            elapsed / 60,
                        )
                        cp = CheckpointManager.merge_results(
                            work_df.iloc[: pos + 1], results, TECH_OUTPUT_COLS
                        )
                        CheckpointManager.save_checkpoint(cp, out_path)
                        CheckpointManager.save_excel(
                            cp, settings.paths.excel_technology
                        )
            finally:
                if _span is not None:
                    try:
                        _span.end(
                            metadata={
                                "n_tagged": n_tagged,
                                "n_not_found": n_not_found,
                                "n_error": n_error,
                                "n_truncated": n_truncated,
                            }
                        )
                    except Exception as end_exc:
                        log.warning(
                            "technology_tagger · Opik span.end() failed: {}",
                            end_exc,
                        )

            result_df = CheckpointManager.merge_results(
                work_df, results, TECH_OUTPUT_COLS
            )
            CheckpointManager.save_checkpoint(result_df, out_path)
            CheckpointManager.save_excel(result_df, settings.paths.excel_technology)

            print("─" * 60)
            print(f"  Tagged       : {n_tagged:,}")
            print(f"  No tech      : {n_not_found:,}")
            print(f"  Errors       : {n_error:,}")
            print(f"  Truncated    : {n_truncated:,}")
            print(f"  Excel        : {settings.paths.excel_technology}")
            print("─" * 60)

            log.info(
                "technology_component · done — {} tagged -> {}",
                n_tagged,
                out_path,
            )
            return result_df
        except Exception as exc:
            log.error("Technology tagging stage failed: {}", exc)
            raise
