import asyncio
import json

import httpx
import pytest
import respx
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from climateclaw.services.streaming import stream_orchestrator
from climateclaw.services.streaming.stream_orchestrator import (
    StreamState,
    stream_with_tools,
)
from climateclaw.services.streaming.stream_variants import (
    SVAssistant,
    SVCode,
    SVCodeOutput,
    SVServerHint,
    SVStreamEnd,
    SVToolCall,
    SVToolOutput,
)
from conftest import DummyMcpManager, register_fake_mcp


def ModelResponseStream(**data):
    return ChatCompletionChunk.model_validate(
        {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test",
            "choices": [
                {"index": i, "finish_reason": None, **choice}
                for i, choice in enumerate(data["choices"])
            ],
        }
    )


@pytest.mark.asyncio
async def test_closing_during_initial_heartbeat_cancels_pending_request(
    patch_registry, patch_thread_storage, monkeypatch
):
    patch_registry({"t-pending": []})
    started = asyncio.Event()
    request_task = None

    async def fake_acomplete(**kwargs):
        nonlocal request_task
        request_task = asyncio.current_task()
        started.set()
        await asyncio.Event().wait()

    async def heartbeats(task):
        await started.wait()
        yield SVServerHint(content={"busy": True})

    monkeypatch.setattr(stream_orchestrator, "_yield_heartbeats_until", heartbeats)
    stream = stream_with_tools(
        model="test",
        thread_id="t-pending",
        messages=[],
        acomplete_func=fake_acomplete,
        stream_state=StreamState(),
        storage=patch_thread_storage,
        store_thread=False,
    )
    try:
        assert isinstance(await anext(stream), SVServerHint)
        await stream.aclose()
        assert request_task.cancelled()
    finally:
        if request_task is not None and not request_task.done():
            request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_mode", ["finish", "cancel", "close", "error"])
async def test_openai_stream_is_closed(patch_registry, patch_thread_storage, exit_mode):
    class TrackedStream(httpx.AsyncByteStream):
        closed = False
        reading = asyncio.Event()

        async def __aiter__(self):
            chunk = {
                "id": "c",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "hello"},
                        "finish_reason": "stop" if exit_mode == "finish" else None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            if exit_mode == "error":
                raise RuntimeError("stream read failed")
            if exit_mode == "cancel":
                self.reading.set()
                await asyncio.Event().wait()
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            self.closed = True

    patch_registry({"t-close": []})
    body = TrackedStream()
    async with AsyncOpenAI(
        base_url="http://gateway/v1",
        api_key="key",
        http_client=httpx.AsyncClient(trust_env=False),
    ) as sdk:
        with respx.mock:
            respx.post("http://gateway/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200, stream=body, headers={"content-type": "text/event-stream"}
                )
            )

            async def fake_acomplete(**kwargs):
                return await sdk.chat.completions.create(
                    model="test", messages=[], stream=True
                )

            stream = stream_with_tools(
                model="test",
                thread_id="t-close",
                messages=[],
                acomplete_func=fake_acomplete,
                stream_state=StreamState(),
                storage=patch_thread_storage,
                store_thread=False,
            )

            async def collect():
                return [item async for item in stream]

            if exit_mode == "cancel":
                task = asyncio.create_task(collect())
                await asyncio.wait_for(body.reading.wait(), timeout=5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif exit_mode == "close":
                async for item in stream:
                    if isinstance(item, SVAssistant):
                        break
                await stream.aclose()
            elif exit_mode == "error":
                with pytest.raises(RuntimeError, match="stream read failed"):
                    await collect()
            else:
                items = await collect()
                assert any(
                    isinstance(item, SVAssistant) and item.content == "hello"
                    for item in items
                )
    assert body.closed


async def fake_assistant_stream():
    yield ModelResponseStream(
        **{
            "choices": [
                {
                    "delta": {"content": "hello "},
                    "finish_reason": None,
                }
            ]
        }
    )
    yield ModelResponseStream(
        **{
            "choices": [
                {
                    "delta": {"content": "world"},
                    "finish_reason": "stop",
                }
            ]
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [False, True])
async def test_stream_skips_usage_chunks_and_uses_only_first_choice(
    patch_registry, patch_thread_storage, refusal
):
    patch_registry({"t-choice": []})

    async def response():
        yield ModelResponseStream(choices=[])
        yield ModelResponseStream(
            choices=[
                {
                    "delta": {"refusal" if refusal else "content": "first"},
                    "finish_reason": "stop",
                },
                {"delta": {"content": "alternative"}, "finish_reason": "stop"},
            ]
        )

    async def fake_acomplete(**kwargs):
        return response()

    items = [
        item
        async for item in stream_with_tools(
            model="test",
            thread_id="t-choice",
            messages=[],
            acomplete_func=fake_acomplete,
            stream_state=StreamState(),
            storage=patch_thread_storage,
            store_thread=False,
        )
    ]
    assert [item.content for item in items if isinstance(item, SVAssistant)] == [
        "first"
    ]
    assert isinstance(items[-1], SVStreamEnd)


def tool_schema(tool_name, properties, required):
    return {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": f"{tool_name} test tool",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


async def fake_tool_call_stream(tool_name, arguments):
    yield ModelResponseStream(
        **{
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": arguments,
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
    )


async def collect_stream_with_code_tool(
    *,
    patch_registry,
    patch_thread_storage,
    monkeypatch,
    thread_id,
    model,
    raw_arguments,
):
    register_fake_mcp(
        patch_registry,
        thread_id,
        DummyMcpManager(
            [
                tool_schema(
                    "code_interpreter",
                    {"code": {"type": "string"}},
                    ["code"],
                )
            ]
        ),
    )
    executed_arguments = None

    async def fake_acomplete(**kwargs):
        return fake_tool_call_stream("code_interpreter", raw_arguments)

    async def fake_run_tool_via_mcp(**kwargs):
        nonlocal executed_arguments
        executed_arguments = kwargs["arguments_json"]
        return json.dumps({"structuredContent": {"stdout": "ok"}})

    monkeypatch.setattr(
        stream_orchestrator,
        "run_tool_via_mcp",
        fake_run_tool_via_mcp,
    )

    items = [
        item
        async for item in stream_with_tools(
            model=model,
            thread_id=thread_id,
            messages=[],
            acomplete_func=fake_acomplete,
            stream_state=StreamState(),
            storage=patch_thread_storage,
            store_thread=False,
        )
    ]

    return items, executed_arguments


@pytest.mark.asyncio
async def test_stream_with_tools_consumes_async_iterator_response(
    patch_registry, patch_thread_storage
):
    patch_registry({"t-stream": []})

    async def fake_acomplete(**kwargs):
        assert kwargs["stream"] is True
        return fake_assistant_stream()

    items = [
        item
        async for item in stream_with_tools(
            model="test-model",
            thread_id="t-stream",
            messages=[],
            acomplete_func=fake_acomplete,
            stream_state=StreamState(),
            storage=patch_thread_storage,
            store_thread=False,
        )
    ]

    assert items == [
        SVAssistant(content="hello "),
        SVAssistant(content="world"),
        SVStreamEnd(content="Stream ended."),
    ]


@pytest.mark.parametrize("call_count", [1, 2])
@pytest.mark.parametrize("has_text", [True, False])
@pytest.mark.asyncio
async def test_run_stream_sends_text_and_tool_calls_as_one_assistant_message(
    patch_registry, patch_thread_storage, monkeypatch, call_count, has_text
):
    thread_id = "t-mixed-response"
    register_fake_mcp(
        patch_registry,
        thread_id,
        DummyMcpManager(
            [tool_schema("lookup", {"query": {"type": "string"}}, ["query"])]
        ),
    )
    calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps({"query": str(i)})},
        }
        for i in range(call_count)
    ]

    async def mixed_response():
        yield ModelResponseStream(**{"choices": [{"delta": {"content": "\n\n"}}]})
        if has_text:
            yield ModelResponseStream(**{"choices": [{"delta": {"content": "Let"}}]})
            yield ModelResponseStream(**{"choices": [{"delta": {"content": " "}}]})
        yield ModelResponseStream(
            **{
                "choices": [
                    {
                        "delta": {
                            "content": "me check." if has_text else "\t",
                            "tool_calls": [
                                dict(calls[i], index=i * 2)
                                for i in reversed(range(call_count))
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        )

    requests = []

    async def fake_acomplete(**kwargs):
        requests.append(list(kwargs["messages"]))
        if len(requests) == 1:
            return mixed_response()
        return fake_assistant_stream()

    async def fake_run_tool_via_mcp(**kwargs):
        return json.dumps({"structuredContent": {"result": kwargs["arguments_json"]}})

    monkeypatch.setattr(stream_orchestrator, "acomplete", fake_acomplete)
    monkeypatch.setattr(stream_orchestrator, "run_tool_via_mcp", fake_run_tool_via_mcp)
    system_message = {"role": "system", "content": "Use lookup."}
    system_prompt = [system_message]
    items = [
        item
        async for item in stream_orchestrator.run_stream(
            model="gpt-4.1",
            thread_id=thread_id,
            user_input="Find the data.",
            system_prompt=system_prompt,
            storage=patch_thread_storage,
            store_thread=False,
        )
    ]

    first, follow_up = requests
    assert first == [system_message, {"role": "user", "content": "Find the data."}]
    assert follow_up[: len(first)] == first
    assistant, *results = follow_up[len(first) :]
    assert assistant == {
        "role": "assistant",
        "content": "\n\nLet me check." if has_text else None,
        "tool_calls": calls,
    }
    assert [result["role"] for result in results] == ["tool"] * call_count
    assert [result["tool_call_id"] for result in results] == [
        call["id"] for call in calls
    ]
    assert [item.id for item in items if isinstance(item, SVToolCall)] == [
        call["id"] for call in calls
    ]
    assert [item.content for item in items if isinstance(item, SVAssistant)] == [
        *(["\n\nLet", " ", "me check."] if has_text else []),
        "hello ",
        "world",
    ]
    history = await stream_orchestrator.get_conv_messages(thread_id)
    assert [
        item.content for item in history or [] if isinstance(item, SVAssistant)
    ] == (["\n\nLet me check.", "hello world"] if has_text else ["hello world"])
    assert isinstance(items[-1], SVStreamEnd)
    assert system_prompt == [system_message]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_index", [0, 4])
async def test_missing_tool_call_id_rejects_batch_before_execution(
    patch_registry, patch_thread_storage, monkeypatch, missing_index
):
    thread_id = "t-missing-call-id"
    register_fake_mcp(
        patch_registry,
        thread_id,
        DummyMcpManager(
            [tool_schema("lookup", {"query": {"type": "string"}}, ["query"])]
        ),
    )
    executed = []

    async def response():
        yield ModelResponseStream(
            choices=[
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": idx,
                                **(
                                    {"id": f"call_{idx}"}
                                    if idx != missing_index
                                    else {}
                                ),
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"query":"ice"}',
                                },
                            }
                            for idx in [0, 4]
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        )

    async def fake_acomplete(**kwargs):
        return response()

    async def run_tool(**kwargs):
        executed.append(kwargs)
        return json.dumps({"structuredContent": {"result": "ok"}})

    monkeypatch.setattr(stream_orchestrator, "run_tool_via_mcp", run_tool)
    with pytest.raises(ValueError, match=f"index {missing_index} is missing an ID"):
        async for _ in stream_with_tools(
            model="gpt-4.1",
            thread_id=thread_id,
            messages=[],
            acomplete_func=fake_acomplete,
            stream_state=StreamState(),
            storage=patch_thread_storage,
            store_thread=False,
        ):
            pass
    assert executed == []


@pytest.mark.asyncio
async def test_stream_with_tools_rejects_malformed_code_arguments_without_mcp_call(
    patch_registry,
    patch_thread_storage,
    monkeypatch,
):
    thread_id = "t-malformed-code"
    register_fake_mcp(
        patch_registry,
        thread_id,
        DummyMcpManager(
            [
                tool_schema(
                    "code_interpreter",
                    {"code": {"type": "string"}},
                    ["code"],
                )
            ]
        ),
    )
    tool_was_called = False

    async def fake_acomplete(**kwargs):
        return fake_tool_call_stream("code_interpreter", '{"source": "print(1)"}')

    async def fake_run_tool_via_mcp(**kwargs):
        nonlocal tool_was_called
        tool_was_called = True
        return "{}"

    monkeypatch.setattr(
        stream_orchestrator,
        "run_tool_via_mcp",
        fake_run_tool_via_mcp,
    )

    items = [
        item
        async for item in stream_with_tools(
            model="gemma4:31b",
            thread_id=thread_id,
            messages=[],
            acomplete_func=fake_acomplete,
            stream_state=StreamState(),
            storage=patch_thread_storage,
            store_thread=False,
        )
    ]

    assert tool_was_called is False
    assert SVCode(content='{"code": ""}', id="call_1") in items
    code_outputs = [item for item in items if isinstance(item, SVCodeOutput)]
    assert len(code_outputs) == 1
    assert "Invalid code_interpreter arguments" in str(code_outputs[0].content)


@pytest.mark.asyncio
async def test_stream_with_tools_streams_raw_code_chunks_for_non_local_models(
    patch_registry,
    patch_thread_storage,
    monkeypatch,
):
    # OpenAI models can stream tool-call arguments incrementally, so the backend
    # forwards those raw chunks to the client as soon as they arrive. The arguments
    # are still normalized later before tool execution for every model. In theory,
    # if an OpenAI model streamed malformed arguments like in this test, the client
    # could fail before normalization happens. However, we keep the existing streaming
    # behavior because this has not occurred with OpenAI models in practice.

    raw_arguments = '{"args": {"code": "print(1)"}, "tool": "code_interpreter"}'

    items, executed_arguments = await collect_stream_with_code_tool(
        patch_registry=patch_registry,
        patch_thread_storage=patch_thread_storage,
        monkeypatch=monkeypatch,
        thread_id="t-non-local-code",
        model="gpt-4.1",
        raw_arguments=raw_arguments,
    )

    assert json.loads(executed_arguments) == {"code": "print(1)"}
    assert [item for item in items if isinstance(item, SVCode)] == [
        SVCode(content=raw_arguments, id="call_1")
    ]


@pytest.mark.asyncio
async def test_stream_with_tools_handles_arguments_streamed_across_chunks(
    patch_registry,
    patch_thread_storage,
    monkeypatch,
):
    # gpt-4.1 streams tool-call arguments incrementally: only the first delta
    # carries the call ID and name; later deltas have no "id" key.
    thread_id = "t-streamed-args"
    register_fake_mcp(
        patch_registry,
        thread_id,
        DummyMcpManager(
            [tool_schema("code_interpreter", {"code": {"type": "string"}}, ["code"])]
        ),
    )
    arg_chunks = ['{"', 'code": "', 'print(1)"}']

    async def streamed_tool_call():
        yield ModelResponseStream(
            **{
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "arguments": "",
                                        "name": "code_interpreter",
                                    },
                                    "type": "function",
                                    "index": 0,
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            }
        )
        for i, chunk in enumerate(arg_chunks):
            yield ModelResponseStream(
                **{
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "function": {"arguments": chunk},
                                        "type": "function",
                                        "index": 0,
                                    }
                                ]
                            },
                            "finish_reason": (
                                "tool_calls" if i == len(arg_chunks) - 1 else None
                            ),
                        }
                    ]
                }
            )

    async def fake_acomplete(**kwargs):
        return streamed_tool_call()

    executed_arguments = None

    async def fake_run_tool_via_mcp(**kwargs):
        nonlocal executed_arguments
        executed_arguments = kwargs["arguments_json"]
        return json.dumps({"structuredContent": {"stdout": "ok"}})

    monkeypatch.setattr(stream_orchestrator, "run_tool_via_mcp", fake_run_tool_via_mcp)

    items = [
        item
        async for item in stream_with_tools(
            model="gpt-4.1",
            thread_id=thread_id,
            messages=[],
            acomplete_func=fake_acomplete,
            stream_state=StreamState(),
            storage=patch_thread_storage,
            store_thread=False,
        )
    ]

    assert json.loads(executed_arguments) == {"code": "print(1)"}
    assert [item for item in items if isinstance(item, SVCode)] == [
        SVCode(content=chunk, id="call_1") for chunk in arg_chunks
    ]
    assert [item.id for item in items if isinstance(item, SVCodeOutput)] == ["call_1"]


@pytest.mark.parametrize(
    "model",
    [
        "gemma4:31b",
        "qwen3.6:latest",
        "mistral-small:latest",
    ],
)
@pytest.mark.asyncio
async def test_stream_with_tools_emits_normalized_code_later_for_local_models(
    patch_registry,
    patch_thread_storage,
    monkeypatch,
    model,
):
    raw_arguments = '{"args": {"code": "print(1)"}, "tool": "code_interpreter"}'

    items, executed_arguments = await collect_stream_with_code_tool(
        patch_registry=patch_registry,
        patch_thread_storage=patch_thread_storage,
        monkeypatch=monkeypatch,
        thread_id=f"t-local-code-{model}",
        model=model,
        raw_arguments=raw_arguments,
    )

    assert json.loads(executed_arguments) == {"code": "print(1)"}
    assert [item for item in items if isinstance(item, SVCode)] == [
        SVCode(content='{"code": "print(1)"}', id="call_1")
    ]


@pytest.mark.asyncio
async def test_stream_with_tools_normalizes_wrapped_arguments_before_tool_execution(
    patch_registry,
    patch_thread_storage,
    monkeypatch,
):
    thread_id = "t-wrapped-tool"
    register_fake_mcp(
        patch_registry,
        thread_id,
        DummyMcpManager(
            [
                tool_schema(
                    "code_interpreter",
                    {"code": {"type": "string"}},
                    ["code"],
                )
            ]
        ),
    )
    executed_arguments = None

    async def fake_acomplete(**kwargs):
        return fake_tool_call_stream(
            "code_interpreter",
            '{"args": {"code": "print(1)"}, "tool": "code_interpreter"}',
        )

    async def fake_run_tool_via_mcp(**kwargs):
        nonlocal executed_arguments
        executed_arguments = kwargs["arguments_json"]
        return json.dumps({"structuredContent": {"result": "ok"}})

    monkeypatch.setattr(
        stream_orchestrator,
        "run_tool_via_mcp",
        fake_run_tool_via_mcp,
    )

    items = [
        item
        async for item in stream_with_tools(
            model="gemma4:31b",
            thread_id=thread_id,
            messages=[],
            acomplete_func=fake_acomplete,
            stream_state=StreamState(),
            storage=patch_thread_storage,
            store_thread=False,
        )
    ]

    assert json.loads(executed_arguments) == {"code": "print(1)"}
    assert (
        SVCode(
            content='{"code": "print(1)"}',
            id="call_1",
        )
        in items
    )


@pytest.mark.asyncio
async def test_stream_with_tools_preserves_raw_invalid_non_code_tool_call(
    patch_registry,
    patch_thread_storage,
    monkeypatch,
):
    thread_id = "t-invalid-web-search"
    raw_arguments = '{"q": "climate data"}'
    register_fake_mcp(
        patch_registry,
        thread_id,
        DummyMcpManager(
            [
                tool_schema(
                    "web_search",
                    {"query": {"type": "string"}},
                    ["query"],
                )
            ]
        ),
    )
    tool_was_called = False

    async def fake_acomplete(**kwargs):
        return fake_tool_call_stream("web_search", raw_arguments)

    async def fake_run_tool_via_mcp(**kwargs):
        nonlocal tool_was_called
        tool_was_called = True
        return "{}"

    monkeypatch.setattr(
        stream_orchestrator,
        "run_tool_via_mcp",
        fake_run_tool_via_mcp,
    )

    items = [
        item
        async for item in stream_with_tools(
            model="gpt-5",
            thread_id=thread_id,
            messages=[],
            acomplete_func=fake_acomplete,
            stream_state=StreamState(),
            storage=patch_thread_storage,
            store_thread=False,
        )
    ]

    assert tool_was_called is False
    assert (
        SVToolCall(
            content=raw_arguments,
            id="call_1",
            tool_name="web_search",
        )
        in items
    )
    tool_outputs = [item for item in items if isinstance(item, SVToolOutput)]
    assert len(tool_outputs) == 1
    assert "Invalid arguments for tool web_search" in str(tool_outputs[0].content)
