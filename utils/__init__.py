"""utils — Cross-stage utilities for the Springwise pipeline."""

from .checkpoint import CheckpointManager
from .client import LlmClientFactory
from .logging_setup import LoggingConfigurator
from .opik_setup import OpikManager
from .retry import RetryExecutor

build_structured_client = LlmClientFactory.build_structured_client
save_checkpoint = CheckpointManager.save_checkpoint
load_checkpoint = CheckpointManager.load_checkpoint
already_processed = CheckpointManager.already_processed
merge_results = CheckpointManager.merge_results
save_excel = CheckpointManager.save_excel
unprocessed_mask = CheckpointManager.unprocessed_mask
call_with_retry = RetryExecutor().call
configure_logging = LoggingConfigurator.configure

__all__ = [
    "CheckpointManager",
    "LlmClientFactory",
    "LoggingConfigurator",
    "OpikManager",
    "RetryExecutor",
    "build_structured_client",
    "save_checkpoint",
    "load_checkpoint",
    "already_processed",
    "merge_results",
    "save_excel",
    "unprocessed_mask",
    "call_with_retry",
    "configure_logging",
]
