"""utils/client.py — Factory helpers for LangChain LLM clients.

All pipeline stages use ``build_structured_client`` which binds a Pydantic
schema to the LLM via ``with_structured_output``, returning a typed
``Runnable`` that yields validated schema instances without manual JSON
parsing in every component.

Opik tracing is injected transparently via ``OpikTracer`` callbacks when
the ``opik`` package is installed and ``OPIK_ENABLED`` is not ``false``.
"""

from __future__ import annotations

from typing import Type

from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable
from loguru import logger
from pydantic import BaseModel

from config import settings
from utils.opik_setup import OpikManager


class LlmClientFactory:
    """Factory for creating LangChain structured-output LLM clients.

    Reads model configuration from the global ``settings`` object.
    All methods are static; this class is a logical namespace.
    """

    @staticmethod
    def build_structured_client(
        schema: Type[BaseModel],
        *,
        model: str | None = None,
        model_provider: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        method: str = "function_calling",
    ) -> Runnable:
        """Build a structured-output LangChain chain bound to a Pydantic schema.

        Args:
            schema: Pydantic ``BaseModel`` subclass defining the output structure.
            model: Model identifier override. Defaults to ``settings.model.name``.
            model_provider: Provider override (e.g. ``"openai"``).
            temperature: Sampling temperature override.
            max_tokens: Maximum output tokens override.
            method: Structured-output binding method passed to
                ``with_structured_output`` (e.g. ``"function_calling"``).

        Returns:
            LangChain ``Runnable`` that yields instances of *schema*.

        Raises:
            Exception: On any LangChain initialisation failure.
        """
        try:
            llm = init_chat_model(
                model=model or settings.model.name,
                model_provider=model_provider or settings.model.provider,
                temperature=(
                    temperature
                    if temperature is not None
                    else settings.model.temperature
                ),
                max_tokens=(
                    max_tokens if max_tokens is not None else settings.model.max_tokens
                ),
                api_key=settings.api_key or None,
                callbacks=OpikManager.callbacks(),
            )
            return llm.with_structured_output(schema, method=method)
        except Exception as exc:
            logger.error(
                "Failed to build structured client (schema={}, model={}): {}",
                schema.__name__,
                settings.model.name,
                exc,
            )
            raise
