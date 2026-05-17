"""config — Pipeline configuration package.

Simple OmegaConf-based configuration system:
    - config/config.yaml: All non-secret settings as variables
    - .env: Secrets only (PIPELINE_API_KEY)

Usage::

    from config import settings
    from config.loader import ConfigLoader

    settings.model.name
    settings.paths.output_dir
    settings.api_key
"""

from .loader import ConfigLoader, settings

ensure_dirs = ConfigLoader.ensure_dirs
get_checkpoint_map = ConfigLoader.get_checkpoint_map
get_config_path = ConfigLoader.get_config_path
get_excel_map = ConfigLoader.get_excel_map
load_config = ConfigLoader().load

__all__ = [
    "settings",
    "ConfigLoader",
    "load_config",
    "get_config_path",
    "ensure_dirs",
    "get_checkpoint_map",
    "get_excel_map",
]
