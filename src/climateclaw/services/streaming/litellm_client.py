from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

from openai import AsyncOpenAI, AsyncStream, Timeout
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import Response, ResponseStreamEvent

from climateclaw.core.logging_setup import REQUEST_ID_HEADER, get_request_id
from climateclaw.core.settings import get_settings

# ──── Settings ──────────────────────────────────────────────────────────────────


def _getenv_litellm(name: str) -> str:
    """Read CLIMATECLAW_LITELLM_<name>, else CLIMATECLAW_LITE_LLM_<name>."""
    return (
        os.getenv(f"CLIMATECLAW_LITELLM_{name}")
        or os.getenv(f"CLIMATECLAW_LITE_LLM_{name}")
        or ""
    )


# Key to call the LiteLLM proxy with.
LITELLM_API_KEY = _getenv_litellm("API_KEY")
# Optional bearer to satisfy proxies that require it.
OPENAI_API_KEY = os.getenv("CLIMATECLAW_OPENAI_API_KEY", "")

# ──── Helpers ───────────────────────────────────────────────────────────────────

type CompletionResult = (
    ChatCompletion
    | Response
    | AsyncStream[ChatCompletionChunk]
    | AsyncStream[ResponseStreamEvent]
)

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    """
    Return the shared client for the configured LiteLLM gateway.
    An OpenAI-compatible client is used to interact with the LiteLLM gateway, because LiteLLM
    exposes an OpenAI-compatible API and the OpenAI async SDK can be used to interact with it.
    """
    global _client
    if _client is None:
        address = get_settings().LITE_LLM_ADDRESS.rstrip("/")
        if not address.endswith("/v1"):
            address += "/v1"
        _client = AsyncOpenAI(
            base_url=address,
            api_key=LITELLM_API_KEY or OPENAI_API_KEY,
            timeout=Timeout(60.0, read=300.0, write=30.0, connect=30.0),
            max_retries=2,
        )
    return _client


async def close_client() -> None:
    """Close the shared client, allowing a later application lifespan to recreate it."""
    global _client
    if _client is not None:
        client, _client = _client, None
        await client.close()


def _request_headers() -> dict[str, str]:
    request_id = get_request_id()
    return {REQUEST_ID_HEADER: request_id} if request_id else {}


# ──── Public API ────────────────────────────────────────────────────────────────


async def list_models() -> list[str]:
    """Return the model IDs in the gateway's order."""
    page = await get_client().models.list(
        extra_headers=_request_headers(), timeout=30.0
    )
    return [model.id for model in page.data if model.id]


async def acomplete(
    *,
    model: str,
    endpoint: str = "v1/chat/completions",
    messages: Iterable[dict[str, Any]],
    stream: bool = False,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str = "auto",
    temperature: float | None = None,
    max_tokens: int | None = None,
    extra_params: dict[str, Any] | None = None,
) -> CompletionResult:
    """Call Chat Completions or Responses on the configured gateway.
    Pass gateway-specific parameters through `extra_params`.
    """
    is_responses_api = endpoint.strip("/").endswith("responses")

    payload: dict[str, Any] = {
        "model": model,
        "stream": stream,
        "input" if is_responses_api else "messages": list(messages),
    }
    if tools:
        payload.update(tools=tools, tool_choice=tool_choice)
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_output_tokens" if is_responses_api else "max_tokens"] = max_tokens
    if extra_params:
        payload.update(extra_params)
    request_id = get_request_id()
    headers = dict(payload.get("extra_headers") or {})
    if request_id:
        headers = {
            key: value
            for key, value in headers.items()
            if key.lower() != REQUEST_ID_HEADER.lower()
        }
        headers.update(_request_headers())
        metadata = payload.get("metadata")
        payload["metadata"] = {
            **(metadata if isinstance(metadata, dict) else {}),
            "request_id": request_id,
        }
    payload["extra_headers"] = headers

    client = get_client()
    if is_responses_api:
        return await client.responses.create(**payload)
    return await client.chat.completions.create(**payload)


def first_text(resp: Any) -> str:
    """Return assistant text or refusal from a typed Chat Completion or Response."""
    if isinstance(resp, ChatCompletion):
        if not resp.choices:
            return ""
        message = resp.choices[0].message
        return message.content if message.content is not None else message.refusal or ""

    if isinstance(resp, Response):
        if not resp.output:
            return ""
        # Prefer top-level output_text if available
        if resp.output_text:
            return resp.output_text

        parts: list[str] = []
        for item in resp.output:
            if item.type == "message":
                for content in item.content:
                    if content.type in ("output_text", "text"):
                        parts.append(content.text)
                    elif content.type == "refusal":
                        parts.append(content.refusal)
        return "".join(parts)

    return ""


def tool_calls(resp: Any) -> list[dict[str, Any]]:
    """Normalize function calls from typed Chat Completions or Responses."""
    if isinstance(resp, ChatCompletion):
        if not resp.choices:
            return []
        return [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in resp.choices[0].message.tool_calls or []
            if call.type == "function"
        ]

    if isinstance(resp, Response):
        return [
            {
                "id": item.call_id or item.id,
                "type": "function",
                "function": {"name": item.name, "arguments": item.arguments},
            }
            for item in resp.output or []
            if item.type == "function_call" and item.name
        ]

    return []
