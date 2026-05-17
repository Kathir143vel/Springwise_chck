"""main.py — Entry point for the SpringWise pipeline."""

from __future__ import annotations

from loguru import logger


class Main:
    """Entry point wrapper for the SpringWise pipeline."""

    def run(self) -> None:
        """Execute the pipeline entry point."""
        try:
            logger.info("SpringWise pipeline starting.")
            print("Hello from springwise-pipeline-modified!")
        except Exception as exc:
            logger.error(f"Pipeline failed with unexpected error: {exc}")
            raise
