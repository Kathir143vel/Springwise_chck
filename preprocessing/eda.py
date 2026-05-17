"""preprocessing/eda.py — Exploratory data analysis and post-preprocessing analytics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger as log

from ._language import LanguageDetector


class EdaReporter:
    """Generates EDA reports and visualisations for the raw article corpus.

    Call :meth:`run` for the full EDA, or :meth:`analyse_preprocessed`
    for the post-preprocessing summary.
    """

    def __init__(self, output_dir: str | Path = "outputs") -> None:
        """Initialise the reporter with an output directory.

        Args:
            output_dir: Directory where plots and reports are written.
        """
        self._output_dir = Path(output_dir)

    def run(self, df: pd.DataFrame) -> None:
        """Run the full EDA report and save plots.

        Args:
            df: Raw article DataFrame.
        """
        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)

            print("─" * 60)
            print("EDA REPORT")
            print("─" * 60)

            print("\n[1] DTYPES & NON-NULL COUNTS")
            print(df.dtypes.to_string())

            print("\n[2] NULL COUNTS PER COLUMN")
            null_counts = df.isnull().sum()
            null_pct = (null_counts / len(df) * 100).round(2)
            null_df = pd.DataFrame({"null_count": null_counts, "null_%": null_pct})
            print(null_df[null_df.null_count > 0].to_string())

            print("\n[3] ARTICLES PER SCRAPER")
            src = df["scraper_id"].value_counts().reset_index()
            src.columns = ["scraper_id", "count"]
            print(src.to_string(index=False))

            print("\n[4] INSTITUTION TYPE DISTRIBUTION")
            if "institution_type" in df.columns:
                inst = df["institution_type"].fillna("Unknown").value_counts()
                print(inst.to_string())
            else:
                inst = pd.Series(dtype=int)
                print("  Column 'institution_type' not found.")

            print("\n[5] DATE RANGE")
            if "article_published_date" in df.columns:
                df = df.copy()
                df["article_published_date"] = pd.to_datetime(
                    df["article_published_date"], errors="coerce"
                )
                valid_dates = df["article_published_date"].dropna()
                if not valid_dates.empty:
                    print(f"  Earliest  : {valid_dates.min()}")
                    print(f"  Latest    : {valid_dates.max()}")
                    print(
                        f"  Null dates: {df['article_published_date'].isnull().sum()}"
                    )

            print("\n[6] ARTICLE CONTENT LENGTH (characters)")
            if "article_content" in df.columns:
                df = df.copy()
                df["content_len"] = df["article_content"].fillna("").apply(len)
                print(df["content_len"].describe().round(0).to_string())
                print(f"  Empty content      : {(df['content_len'] == 0).sum()}")
                print(f"  Very short (<100)  : {(df['content_len'] < 100).sum()}")

            print("\n[7] LANGUAGE DETECTION (full corpus sample)")
            if "article_content" in df.columns:
                lang_counts = Counter(
                    LanguageDetector().detect(t)
                    for t in df["article_content"].fillna("")
                )
                for lang, count in lang_counts.most_common():
                    print(f"  {lang:<12}: {count}")

            self._plot_eda(df, src, inst)

            print("\n" + "─" * 60)
            print("EDA COMPLETE")
            print("─" * 60 + "\n")
        except Exception as exc:
            log.error("EDA report failed: %s", exc)
            raise

    def _plot_eda(
        self,
        df: pd.DataFrame,
        src: pd.DataFrame,
        inst: pd.Series,  # type: ignore[type-arg]
    ) -> None:
        """Save a 2×2 EDA plot grid to disk.

        Args:
            df: Article DataFrame (may contain ``content_len`` column).
            src: Scraper-ID value-count DataFrame.
            inst: Institution-type value-count Series.
        """
        try:
            fig, axes = plt.subplots(2, 2, figsize=(16, 10))
            fig.suptitle("EDA — Article Corpus", fontsize=14, fontweight="bold")

            ax = axes[0, 0]
            if not src.empty:
                labels = [f"S{row.scraper_id}" for _, row in src.iterrows()]
                ax.barh(labels, src["count"].values, color="#534AB7")
                ax.set_title("Articles per Scraper")
                ax.set_xlabel("Count")
                ax.invert_yaxis()

            ax = axes[0, 1]
            if not inst.empty:
                inst_plot = inst.head(8)
                ax.bar(range(len(inst_plot)), inst_plot.values, color="#0F6E56")
                ax.set_xticks(range(len(inst_plot)))
                ax.set_xticklabels(inst_plot.index, rotation=30, ha="right", fontsize=9)
                ax.set_title("Institution Type Distribution")
                ax.set_ylabel("Count")

            ax = axes[1, 0]
            if "content_len" in df.columns and not df["content_len"].empty:
                content_lens = df["content_len"].clip(
                    upper=df["content_len"].quantile(0.99)
                )
                ax.hist(
                    content_lens,
                    bins=40,
                    color="#854F0B",
                    edgecolor="white",
                    linewidth=0.5,
                )
                ax.set_title("Article Content Length (chars, 99th pct capped)")
                ax.set_xlabel("Characters")
                ax.set_ylabel("Count")

            ax = axes[1, 1]
            if "article_published_date" in df.columns:
                monthly = (
                    df["article_published_date"]
                    .dropna()
                    .dt.to_period("M")
                    .value_counts()
                    .sort_index()
                )
                if not monthly.empty:
                    ax.bar(range(len(monthly)), monthly.values, color="#185FA5")
                    step = max(1, len(monthly) // 6)
                    ax.set_xticks(range(0, len(monthly), step))
                    ax.set_xticklabels(
                        [str(monthly.index[i]) for i in range(0, len(monthly), step)],
                        rotation=30,
                        ha="right",
                        fontsize=9,
                    )
                    ax.set_title("Articles Published Over Time")
                    ax.set_ylabel("Count")

            plt.tight_layout()
            plot_path = self._output_dir / "eda_plots.png"
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()
            log.info("EDA plots saved -> %s", plot_path)
        except Exception as exc:
            log.error("EDA plotting failed: %s", exc)
            raise

    def analyse_preprocessed(self, clean_df: pd.DataFrame) -> None:
        """Print post-preprocessing statistics and save a summary plot.

        Args:
            clean_df: Cleaned article DataFrame as returned by the
                preprocessing stage.
        """
        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)

            print("\n" + "─" * 60)
            print("POST-PREPROCESSING ANALYSIS")
            print("─" * 60)

            total = len(clean_df)
            print(f"\nTotal articles          : {total}")
            print(f"Empty after cleaning    : {clean_df['is_empty'].sum()}")
            print(f"Very short (<100 chars) : {clean_df['is_very_short'].sum()}")

            non_en = clean_df["is_non_english"].sum()
            print(f"Non-English (dropped)   : {non_en}")
            if non_en:
                lang_dist = clean_df.loc[
                    clean_df["is_non_english"], "language"
                ].value_counts()
                for lang, cnt in lang_dist.items():
                    print(f"  {lang:<12}: {cnt}")

            print("\n[SOURCE TYPE DISTRIBUTION]")
            for stype, cnt in clean_df["source_type"].value_counts().items():
                print(f"  {stype:<35}: {cnt}")

            self._plot_post_processing(clean_df)
        except Exception as exc:
            log.error("Post-preprocessing analysis failed: %s", exc)
            raise

    def _plot_post_processing(self, clean_df: pd.DataFrame) -> None:
        """Save a post-preprocessing summary plot.

        Args:
            clean_df: Cleaned article DataFrame.
        """
        try:
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            fig.suptitle("Post-Preprocessing Analysis", fontsize=13, fontweight="bold")

            src_dist = clean_df["source_type"].value_counts()
            ax.barh(src_dist.index, src_dist.values, color="#185FA5")
            ax.set_title("Article Count by Source Type")
            ax.set_xlabel("Count")

            plt.tight_layout()
            plot_path = self._output_dir / "post_preprocessing_plots.png"
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()
            log.info("Post-preprocessing plot saved -> %s", plot_path)
        except Exception as exc:
            log.error("Post-preprocessing plotting failed: %s", exc)
            raise
