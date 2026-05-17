"""config/loader.py — Simple configuration loader using OmegaConf.

Loads configuration from:
    - config/config.yaml (non-secret settings)
    - .env file (secrets like PIPELINE_API_KEY)

All settings are defined directly in config.yaml - no derived properties.

Usage::

    from config import settings

    settings.model.name
    settings.paths.output_dir
    settings.paths.checkpoint_quality_check
    settings.api_key
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

load_dotenv()

logger = logging.getLogger(__name__)


class ConfigLoader:
    """Loads and provides access to the pipeline OmegaConf configuration.

    Reads ``config/config.yaml`` for non-secret settings and merges
    secrets from the ``.env`` file at import time.
    """

    def __init__(self, config_file: str = "config/config.yaml") -> None:
        """Initialise the loader with the path to the YAML config file.

        Args:
            config_file: Path to config.yaml (relative to project root).
        """
        self._config_file = config_file

    @staticmethod
    def _convert_paths(cfg: DictConfig) -> None:
        """Recursively convert all string paths to Path objects in config.

        Args:
            cfg: OmegaConf DictConfig to mutate in-place.
        """
        if hasattr(cfg, "paths"):
            for key in cfg.paths:
                cfg.paths[key] = Path(cfg.paths[key])
        if hasattr(cfg, "logging") and hasattr(cfg.logging, "file"):
            cfg.logging.file = Path(cfg.logging.file)

    def load(self) -> DictConfig:
        """Load configuration from YAML file and merge with environment secrets.

        Returns:
            OmegaConf DictConfig object with all settings as variables.

        Raises:
            FileNotFoundError: If config.yaml is not found.
        """
        config_path = Path(self._config_file)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        try:
            _loaded = OmegaConf.load(config_path)
            if not isinstance(_loaded, DictConfig):
                raise TypeError(f"Expected DictConfig, got {type(_loaded)}")
            cfg: DictConfig = _loaded
        except Exception as exc:
            logger.error("Failed to parse config file '%s': %s", config_path, exc)
            raise

        cfg.api_key = os.environ.get("PIPELINE_API_KEY", "")
        self._convert_paths(cfg)
        return cfg

    @staticmethod
    def get_config_path() -> Path:
        """Return the absolute path to config.yaml.

        Returns:
            Absolute Path object pointing to the config YAML file.
        """
        return Path(__file__).parent / "config.yaml"

    @staticmethod
    def ensure_dirs(cfg: DictConfig) -> None:
        """Create all required directories if they don't exist.

        Args:
            cfg: Loaded OmegaConf settings object.

        Raises:
            OSError: If a directory cannot be created (e.g. permission error).
        """
        dirs = [
            cfg.paths.data_dir,
            cfg.paths.intermediate_dir,
            cfg.paths.output_dir,
            cfg.logging.file.parent,
        ]
        for directory in dirs:
            try:
                Path(directory).mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.error("Failed to create directory '%s': %s", directory, exc)
                raise

    @staticmethod
    def get_checkpoint_map(cfg: DictConfig) -> dict[str, Path]:
        """Return mapping of stage names to checkpoint paths.

        Stage order reflects the actual pipeline execution sequence:
        preprocessing → innovation → quality_check → pillar → technology.

        Args:
            cfg: Loaded OmegaConf settings object.

        Returns:
            Dict mapping stage name strings to checkpoint Path objects.
        """
        return {
            "preprocessing": cfg.paths.checkpoint_preprocessing,
            "innovation": cfg.paths.checkpoint_innovation,
            "quality_check": cfg.paths.checkpoint_quality_check,
            "pillar": cfg.paths.checkpoint_pillar,
            "technology": cfg.paths.checkpoint_technology,
        }

    @staticmethod
    def get_excel_map(cfg: DictConfig) -> dict[str, Path]:
        """Return mapping of stage names to Excel output paths.

        Args:
            cfg: Loaded OmegaConf settings object.

        Returns:
            Dict mapping stage name strings to Excel output Path objects.
        """
        return {
            "preprocessing": cfg.paths.excel_preprocessing,
            "innovation": cfg.paths.excel_innovation,
            "quality_check": cfg.paths.excel_quality_check,
            "pillar": cfg.paths.excel_pillar,
            "technology": cfg.paths.excel_technology,
        }


settings: DictConfig = ConfigLoader().load()
