"""utils/opik_setup.py — Opik tracing integration for the SpringWise pipeline.

Provides a lazily-initialised OpikTracer singleton and helpers to attach it
to LangChain chains without breaking any existing call-site code.

Usage::

    from utils.opik_setup import OpikManager

    chain.invoke(inputs, config={"callbacks": OpikManager.callbacks()})
    tracer = OpikManager.tracer()

Environment variables::

    OPIK_API_KEY        — Opik cloud API key (omit for local Comet server)
    OPIK_PROJECT_NAME   — Project name shown in the Opik dashboard
    OPIK_ENABLED        — Set to "false" to disable tracing without code changes

Notes:
    - If ``opik`` is not installed or ``OPIK_ENABLED=false``, every helper
      returns ``None`` / an empty list so the pipeline is unaffected.
    - The tracer is initialised once per process (module-level singleton).
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class OpikManager:
    """Lazily-initialised singleton wrapper around OpikTracer.

    All public methods are class-methods that delegate to the shared
    module-level state, ensuring a single tracer per process.
    """

    _tracer: Any = None
    _available: bool = False
    _initialised: bool = False

    @classmethod
    def _init(cls) -> None:
        """Initialise the OpikTracer singleton (idempotent)."""
        if cls._initialised:
            return
        cls._initialised = True

        try:
            from config import settings

            enabled = bool(settings.opik.enabled)
            project_name = str(settings.opik.project_name)
        except Exception as exc:
            logger.warning("opik_setup · could not read settings: %s", exc)
            enabled = True
            project_name = "springwise-pipeline"

        if not enabled:
            logger.info(
                "opik_setup · tracing disabled via config.yaml opik.enabled=false"
            )
            return

        try:
            import opik
            from opik.integrations.langchain import OpikTracer

            try:
                opik.configure(project_name=project_name, use_local=False)
            except Exception as cfg_exc:
                logger.warning(
                    "opik_setup · opik.configure() failed (%s) — tracing disabled",
                    cfg_exc,
                )
                return

            cls._tracer = OpikTracer()
            cls._available = True
            logger.info(
                "opik_setup · OpikTracer initialised (project='%s')", project_name
            )

        except ImportError:
            logger.warning(
                "opik_setup · 'opik' package not installed — tracing disabled. "
                "Install with: pip install opik"
            )

    @classmethod
    def tracer(cls) -> Any:
        """Return the initialised OpikTracer, or ``None`` if unavailable.

        Returns:
            ``OpikTracer`` instance, or ``None`` when Opik is disabled.
        """
        cls._init()
        return cls._tracer

    @classmethod
    def callbacks(cls) -> list[Any]:
        """Return a LangChain callback list containing the tracer when active.

        Returns:
            ``[OpikTracer]`` or ``[]``.
        """
        cls._init()
        return [cls._tracer] if cls._available and cls._tracer is not None else []

    @classmethod
    def enabled(cls) -> bool:
        """Return ``True`` when OpikTracer was successfully initialised.

        Returns:
            ``bool`` — ``True`` if tracing is active for this process.
        """
        cls._init()
        return cls._available
