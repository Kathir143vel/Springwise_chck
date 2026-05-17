"""utils/retry.py — Unified retry logic with exponential back-off for LLM calls."""

from __future__ import annotations

import time
from typing import Any, Callable

from loguru import logger as log

from config import settings


class RetryExecutor:
    """Executes a callable with exponential back-off retry on failure.

    Distinguishes rate-limit errors (which back off more aggressively) from
    general transient errors (which use the base delay).
    """

    def __init__(
        self,
        max_retries: int | None = None,
        retry_base_delay: float | None = None,
    ) -> None:
        """Initialise with optional retry configuration overrides.

        Args:
            max_retries: Maximum number of attempts. Defaults to
                ``settings.retry.max_retries``.
            retry_base_delay: Base delay in seconds between retries.
                Defaults to ``settings.retry.base_delay``.
        """
        self._max_retries = (
            max_retries if max_retries is not None else settings.retry.max_retries
        )
        self._base_delay = (
            retry_base_delay
            if retry_base_delay is not None
            else settings.retry.base_delay
        )

    def call(
        self,
        fn: Callable[..., Any],
        *args: Any,
        idx: int = 0,
        **kwargs: Any,
    ) -> Any:
        """Call *fn* with retry and exponential back-off.

        Args:
            fn: Callable to invoke.
            *args: Positional arguments forwarded to *fn*.
            idx: Row index used in log messages.
            **kwargs: Keyword arguments forwarded to *fn*.

        Returns:
            Return value of *fn* on the first successful attempt.

        Raises:
            RuntimeError: When all retry attempts are exhausted with no success.
        """
        last_exc: BaseException = RuntimeError(
            f"[row {idx}] All {self._max_retries} attempts failed"
        )

        for attempt in range(1, self._max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_rate_limit = "429" in msg or "rate" in msg or "too many" in msg

                if is_rate_limit:
                    wait = self._base_delay * (2 ** (attempt - 1))
                    log.warning(
                        "[row {}] Rate-limit hit (attempt {}/{}) — sleeping {:.0f}s",
                        idx,
                        attempt,
                        self._max_retries,
                        wait,
                    )
                    time.sleep(wait)
                    continue

                wait = self._base_delay
                log.warning(
                    "[row {}] Error on attempt {}/{}: {} — retrying in {:.0f}s",
                    idx,
                    attempt,
                    self._max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)

        log.error(
            "[row {}] All {} attempts failed: {}",
            idx,
            self._max_retries,
            last_exc,
        )
        raise last_exc
