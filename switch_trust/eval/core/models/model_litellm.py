from typing import Any

import litellm
from pydantic import BaseModel

from switch_trust.eval.common import converter_openai
from switch_trust.eval.common.schema import Message
from switch_trust.eval.core.models.model import (
    Model,
    ModelResponse,
)


class LiteLLMModel(Model):
    """Model adapter that delegates to LiteLLM.

    LiteLLM uses the OpenAI message format for all providers, so this
    adapter reuses ``converter_openai`` for serialisation.
    """

    _model: str
    _temperature: float
    _api_key: str | None
    _headers: dict[str, str] | None

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
    ):
        self._model = model
        self._temperature = temperature
        # Both are only forwarded when set: an absent ``api_key`` leaves
        # LiteLLM reading the provider's own env var (``OPENAI_API_KEY`` etc.).
        self._api_key = api_key or None
        self._headers = headers or None

    async def _generate(
        self,
        messages: list[Message],
        *,
        output_schema: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        openai_messages = [converter_openai.from_message(m) for m in messages]
        if output_schema is not None and "response_format" not in kwargs:
            # LiteLLM accepts a Pydantic class and translates it to each
            # provider's structured-output mechanism.
            kwargs["response_format"] = output_schema
        # drop_params lets litellm remove a sampling value the target model
        # rejects instead of raising before the request goes out. Claude >= 4.7
        # and OpenAI reasoning models accept only temperature=1, and
        # stored configs default to 0.0. Models that accept other values still
        # get the configured temperature.
        kwargs.setdefault("drop_params", True)
        if self._api_key is not None:
            kwargs.setdefault("api_key", self._api_key)
        if self._headers is not None:
            kwargs.setdefault("extra_headers", self._headers)
        response = await litellm.acompletion(
            model=self._model,
            messages=openai_messages,
            temperature=kwargs.pop("temperature", self._temperature),
            **kwargs,
        )
        choice = response.choices[0]
        message = converter_openai.to_message(choice.message)
        return ModelResponse(message)
