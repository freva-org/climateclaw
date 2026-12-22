import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest
import respx
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import Response

from climateclaw.core.logging_setup import reset_request_id, set_request_id
from climateclaw.services.streaming import litellm_client as client

PROXY = "http://litellm-test:4000"
CHAT = {
    "id": "chat-1",
    "object": "chat.completion",
    "created": 1,
    "model": "qwen",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }
    ],
}
RESPONSE = {
    "id": "resp-1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "qwen",
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "output": [
        {
            "type": "message",
            "id": "msg-1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hello", "annotations": []}],
        }
    ],
}


@pytest.fixture
async def proxy(monkeypatch):
    sdk = AsyncOpenAI(
        base_url=f"{PROXY}/v1",
        api_key="sk-test",
        max_retries=0,
        http_client=httpx.AsyncClient(trust_env=False),
    )
    monkeypatch.setattr(client, "_client", sdk)
    with respx.mock(assert_all_called=False) as router:
        yield router
    await sdk.close()


@pytest.mark.asyncio
async def test_chat_request_uses_sdk_and_forwards_parameters(proxy):
    route = proxy.post(f"{PROXY}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=CHAT)
    )
    token = set_request_id("req-1")
    try:
        result = await client.acomplete(
            model="qwen",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "lookup"}}],
            tool_choice="required",
            temperature=0.2,
            max_tokens=25,
            extra_params={
                "metadata": {"source": "test"},
                "extra_body": {"custom_param": "value"},
                "extra_headers": {
                    "X-Caller": "test",
                    client.REQUEST_ID_HEADER: "stale",
                },
            },
        )
    finally:
        reset_request_id(token)

    request = route.calls.last.request
    body = json.loads(request.content)
    assert request.headers["Authorization"] == "Bearer sk-test"
    assert request.headers[client.REQUEST_ID_HEADER] == "req-1"
    assert request.headers["X-Caller"] == "test"
    assert body["model"] == "qwen"
    assert body["metadata"] == {"source": "test", "request_id": "req-1"}
    assert body["custom_param"] == "value"
    assert body["tool_choice"] == "required"
    assert body["max_tokens"] == 25
    assert body["temperature"] == 0.2
    assert isinstance(result, ChatCompletion)
    assert client.first_text(result) == "hello"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["v1/chat/completions", "v1/responses"])
async def test_request_id_overrides_metadata_and_case_insensitive_headers(
    proxy, endpoint
):
    route = proxy.post(f"{PROXY}/{endpoint}").mock(
        return_value=httpx.Response(
            200, json=RESPONSE if endpoint.endswith("responses") else CHAT
        )
    )
    extra_params = {
        "metadata": {"source": "caller", "request_id": "stale"},
        "extra_headers": {"x-request-id": "stale"},
    }
    token = set_request_id("current")
    try:
        await client.acomplete(
            model="qwen", endpoint=endpoint, messages=[], extra_params=extra_params
        )
    finally:
        reset_request_id(token)

    assert route.calls.last.request.headers["x-request-id"] == "current"
    assert json.loads(route.calls.last.request.content)["metadata"] == {
        "source": "caller",
        "request_id": "current",
    }
    assert extra_params["extra_headers"]["x-request-id"] == "stale"
    assert extra_params["metadata"]["request_id"] == "stale"


@pytest.mark.asyncio
async def test_responses_request_and_stream(proxy):
    route = proxy.post(f"{PROXY}/v1/responses")
    route.mock(return_value=httpx.Response(200, json=RESPONSE))
    token = set_request_id("response-req")
    try:
        result = await client.acomplete(
            model="qwen",
            endpoint="/v1/responses",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=25,
            extra_params={
                "tools": [{"type": "web_search"}],
                "include": ["web_search_call.action.sources"],
            },
        )
    finally:
        reset_request_id(token)

    body = json.loads(route.calls.last.request.content)
    assert route.calls.last.request.headers[client.REQUEST_ID_HEADER] == "response-req"
    assert body["metadata"] == {"request_id": "response-req"}
    assert body["model"] == "qwen"
    assert body["input"] == [{"role": "user", "content": "hi"}]
    assert body["max_output_tokens"] == 25
    assert body["tools"] == [{"type": "web_search"}]
    assert body["include"] == ["web_search_call.action.sources"]
    assert isinstance(result, Response)
    assert client.first_text(result) == "hello"

    event = {
        "type": "response.output_text.delta",
        "item_id": "m",
        "output_index": 0,
        "content_index": 0,
        "delta": "hi",
        "sequence_number": 1,
    }
    route.mock(
        return_value=httpx.Response(
            200,
            text=f"event: response.output_text.delta\ndata: {json.dumps(event)}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )
    )
    stream = await client.acomplete(
        model="qwen", endpoint="v1/responses", messages=[], stream=True
    )
    events = [event async for event in stream]
    assert json.loads(route.calls.last.request.content)["stream"] is True
    assert events[0].type == "response.output_text.delta"
    assert events[0].delta == "hi"


@pytest.mark.asyncio
async def test_chat_stream_yields_typed_chunks(proxy):
    chunks = [
        {
            "choices": [
                {"index": 0, "delta": {"content": "hello"}, "finish_reason": None}
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    sse = "".join(
        f"data: {json.dumps({'id': 'c', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'qwen', **chunk})}\n\n"
        for chunk in chunks
    )
    proxy.post(f"{PROXY}/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            text=sse + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )
    )
    stream = await client.acomplete(model="qwen", messages=[], stream=True)
    results = [chunk async for chunk in stream]
    assert isinstance(results[0], ChatCompletionChunk)
    assert results[0].choices[0].delta.content == "hello"
    assert results[-1].choices[0].finish_reason == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "path"),
    [
        ("chat/completions", "/v1/chat/completions"),
        ("v1/chat/completions", "/v1/chat/completions"),
        ("v1/responses", "/v1/responses"),
    ],
)
async def test_endpoint_selects_sdk_resource(proxy, endpoint, path):
    route = proxy.post(f"{PROXY}{path}").mock(
        return_value=httpx.Response(
            200, json=RESPONSE if endpoint.endswith("responses") else CHAT
        )
    )
    result = await client.acomplete(model="qwen", endpoint=endpoint, messages=[])
    assert route.called
    assert client.first_text(result) == "hello"


@pytest.mark.asyncio
async def test_model_list_and_request_ids_are_isolated(proxy):
    route = proxy.get(f"{PROXY}/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "model-b",
                        "object": "model",
                        "created": 1,
                        "owned_by": "gateway",
                    },
                    {
                        "id": "model-a",
                        "object": "model",
                        "created": 1,
                        "owned_by": "gateway",
                    },
                ],
            },
        )
    )

    async def request(request_id):
        token = set_request_id(request_id)
        try:
            await asyncio.sleep(0)
            return await client.list_models()
        finally:
            reset_request_id(token)

    assert await asyncio.gather(request("one"), request("two")) == [
        ["model-b", "model-a"],
        ["model-b", "model-a"],
    ]
    assert {call.request.headers[client.REQUEST_ID_HEADER] for call in route.calls} == {
        "one",
        "two",
    }
    assert client.get_client() is client.get_client()


@pytest.mark.asyncio
async def test_model_list_error_is_not_swallowed(proxy):
    proxy.get(f"{PROXY}/v1/models").mock(
        return_value=httpx.Response(401, json={"error": {"message": "invalid key"}})
    )
    with pytest.raises(openai.AuthenticationError, match="invalid key"):
        await client.list_models()


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["v1/chat/completions", "v1/responses"])
@pytest.mark.parametrize("status", [400, 500])
async def test_completion_http_errors_propagate_with_details(proxy, endpoint, status):
    proxy.post(f"{PROXY}/{endpoint}").mock(
        return_value=httpx.Response(
            status, json={"error": {"message": "gateway failed"}}
        )
    )
    with pytest.raises(openai.APIStatusError, match="gateway failed") as error:
        await client.acomplete(model="qwen", endpoint=endpoint, messages=[])
    assert error.value.status_code == status


@pytest.mark.asyncio
async def test_empty_tools_and_no_request_id_omit_optional_fields(proxy):
    route = proxy.post(f"{PROXY}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=CHAT)
    )
    token = set_request_id(None)
    try:
        await client.acomplete(model="qwen", messages=[], tools=[])
    finally:
        reset_request_id(token)
    body = json.loads(route.calls.last.request.content)
    assert not {"metadata", "tools", "tool_choice"} & body.keys()
    assert client.REQUEST_ID_HEADER not in route.calls.last.request.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("address", "key", "fallback", "expected_key"),
    [
        ("http://gateway", "litellm-key", "openai-key", "litellm-key"),
        ("http://gateway/v1/", "", "openai-key", "openai-key"),
    ],
)
async def test_shared_client_configuration_and_shutdown(
    monkeypatch, address, key, fallback, expected_key
):
    monkeypatch.setattr(client, "_client", None)
    monkeypatch.setattr(client, "LITELLM_API_KEY", key)
    monkeypatch.setattr(client, "OPENAI_API_KEY", fallback)
    monkeypatch.setattr(
        client, "get_settings", lambda: SimpleNamespace(LITE_LLM_ADDRESS=address)
    )
    sdk = client.get_client()
    assert str(sdk.base_url) == "http://gateway/v1/"
    assert sdk.api_key == expected_key
    assert isinstance(sdk.timeout, openai.Timeout)
    assert (
        sdk.timeout.connect,
        sdk.timeout.read,
        sdk.timeout.write,
        sdk.timeout.pool,
    ) == (30.0, 300.0, 30.0, 60.0)
    assert sdk is client.get_client()
    await client.close_client()
    assert sdk.is_closed()
    assert client._client is None
    replacement = client.get_client()
    try:
        assert replacement is not sdk
        assert not replacement.is_closed()
    finally:
        await client.close_client()


def test_typed_text_refusal_and_tool_calls():
    chat = ChatCompletion.model_validate(
        {
            **CHAT,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "refusal": "no",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
        }
    )
    response = Response.model_validate(
        {
            **RESPONSE,
            "output": [
                {
                    "type": "message",
                    "id": "msg-1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "no"}],
                },
                {
                    "type": "function_call",
                    "id": "fc-1",
                    "call_id": "call-1",
                    "name": "lookup",
                    "arguments": "{}",
                },
            ],
        }
    )
    expected = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        }
    ]
    assert client.first_text(chat) == client.first_text(response) == "no"
    assert client.tool_calls(chat) == client.tool_calls(response) == expected


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"CLIMATECLAW_LITELLM_API_KEY": "sk-a"}, "sk-a"),
        ({"CLIMATECLAW_LITE_LLM_API_KEY": "sk-b"}, "sk-b"),
        (
            {
                "CLIMATECLAW_LITELLM_API_KEY": "sk-a",
                "CLIMATECLAW_LITE_LLM_API_KEY": "sk-b",
            },
            "sk-a",
        ),
        ({}, ""),
    ],
)
def test_api_key_reads_either_spelling(monkeypatch, env, expected):
    for name in ("CLIMATECLAW_LITELLM_API_KEY", "CLIMATECLAW_LITE_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert client._getenv_litellm("API_KEY") == expected
