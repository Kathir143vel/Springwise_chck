"""utils/logging_setup.py — Loguru configuration for the pipeline.

Industry-standard pattern: a single loguru logger is the sole sink.
All stdlib ``logging.getLogger(__name__)`` calls in this project (and in
third-party libraries like LangChain, OmegaConf, pandas) are intercepted
by ``InterceptHandler`` and re-routed through loguru so every log record
appears in the same format and goes to the same sinks.

References:
    https://loguru.readthedocs.io/en/stable/overview.html
"""

from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path

from loguru import logger


class InterceptHandler(logging.Handler):
    """Route all stdlib ``logging`` records into loguru.

    Install once at startup via
    ``logging.basicConfig(handlers=[InterceptHandler()], ...)``.
    After that, any module that does ``logging.getLogger(__name__).info(...)``
    is transparently forwarded to loguru's sinks.
    """

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record by forwarding it to loguru.

        Args:
            record: The stdlib ``logging.LogRecord`` to forward.
        """
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            logger.warning(
                "Unknown log level '%s'; falling back to numeric level.",
                record.levelname,
            )
            level = record.levelno

        # Walk the call stack to find the true caller, skipping logging internals.
        frame, depth = inspect.currentframe(), 0
        while frame:
            filename = frame.f_code.co_filename
            is_logging = filename == logging.__file__
            is_frozen = "importlib" in filename and "_bootstrap" in filename
            if depth > 0 and not (is_logging or is_frozen):
                break
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


class LoggingConfigurator:
    """Configures loguru as the sole logging backend for the pipeline.

    Removes the default loguru handler, registers colourised stderr and
    optional rotating-file sinks, then installs ``InterceptHandler`` so
    that all stdlib ``logging.getLogger()`` calls (including those in
    third-party libraries) are forwarded to loguru.
    """

    _FMT: str = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
        "<level>{message}</level>"
    )

    @classmethod
    def configure(
        cls,
        log_level: str = "INFO",
        log_file: str | Path | None = None,
        rotation: str = "10 MB",
        retention: str = "7 days",
    ) -> None:
        """Configure loguru sinks and intercept all stdlib logging.

        Args:
            log_level: Minimum log level string (e.g. ``"INFO"``).
            log_file: Optional path for a rotating file sink. If ``None``,
                only the stderr sink is added.
            rotation: File rotation trigger (passed to ``logger.add``).
            retention: Log retention period (passed to ``logger.add``).

        Raises:
            OSError: If the log file directory cannot be created.
        """
        logger.remove()
        logger.add(
            sys.stderr,
            level=log_level,
            format=cls._FMT,
            colorize=True,
            backtrace=True,  # full traceback context on exceptions
            diagnose=False,  # keep False in prod — diagnose=True leaks variable values
        )

        if log_file is not None:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            logger.add(
                str(log_file),
                level=log_level,
                format=cls._FMT,
                rotation=rotation,
                retention=retention,
                encoding="utf-8",
                backtrace=True,
                diagnose=False,
            )

        # Route all stdlib logging (including third-party libs) into loguru.
        logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
