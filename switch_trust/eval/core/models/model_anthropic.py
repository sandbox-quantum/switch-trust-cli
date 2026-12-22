import json
from typing import Any

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from switch_trust.eval.common import converter_anthropic
from switch_trust.eval.common.schema import Content, Message, Role
from switch_trust.eval.core.models.model import Model, ModelResponse
from switch_trust.eval.core.models.response_schema import to_anthropic_tool


# Sampling parameters are never sent to Claude. The anthropic SDK (>= 1.x)
# no longer accepts them on messages.create(), so passing one raises a
# TypeError before any request goes out.
_SAMPLING_PARAMS = ("temperature", "top_p", "top_k")


class AnthropicModel(Model):
    _client: AsyncAnthropic
    _model: str
    _max_tokens: int

    def __init__(
        self,
        client: AsyncAnthropic,
        model: str,
        max_tokens: int = 1024,
        temperature: float | None = None,  # noqa: ARG002 - accepted, not sent
    ):
        # temperature stays in the signature for backwards-compat, because
        # stored model configs and the shared model factory pass it to every
        # SDK-backed type; see `_SAMPLING_PARAMS` for why it is dropped.
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    async def _generate(
        self,
        messages: list[Message],
        *,
        output_schema: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        system_blocks = None
        api_messages = []
        for msg in messages:
            anthropic_msg = converter_anthropic.from_message(msg)
            if msg.content.role == Role.SYSTEM:
                system_blocks = anthropic_msg["content"]
            else:
                api_messages.append(anthropic_msg)

        if not api_messages:
            api_messages = [{"role": "user", "content": ""}]

        for param in _SAMPLING_PARAMS:
            kwargs.pop(param, None)

        create_kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": kwargs.pop("max_tokens", self._max_tokens),
            "messages": api_messages,
            **kwargs,
        }
        if system_blocks is not None:
            create_kwargs["system"] = system_blocks

        if output_schema is not None and "tools" not in create_kwargs:
            # Anthropic has no cross-version response_format: force a single
            # tool whose input_schema is the target schema and read the
            # tool_use input back as the JSON payload.
            tool, tool_choice = to_anthropic_tool(output_schema)
            create_kwargs["tools"] = [tool]
            create_kwargs["tool_choice"] = tool_choice

        response = await self._client.messages.create(**create_kwargs)

        if output_schema is not None:
            for block in response.content:
                if getattr(block, "type", None) == "tool_use":
                    payload = json.dumps(block.input)
                    return ModelResponse(
                        Message(content=Content.text(Role.ASSISTANT, payload)),
                    )

        message = converter_anthropic.to_message(response)
        return ModelResponse(message)
