import json

import pytest

from climateclaw.services.streaming import stream_orchestrator
from climateclaw.services.streaming.stream_orchestrator import (
    StreamState,
    stream_with_tools,
)
from climateclaw.services.streaming.stream_variants import (
    SVAssistant,
    SVCode,
    SVCodeOutput,
    SVStreamEnd,
    SVToolCall,
    SVToolOutput,
)
from conftest import DummyMcpManager, register_fake_mcp


async def fake_assistant_stream():
    yield {
        "choices": [
            {
                "delta": {"content": "hello "},
                "finish_reason": None,
            }
        ]
    }
    yield {
        "choices": [
            {
                "delta": {"content": "world"},
                "finish_reason": "stop",
            }
        ]
    }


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
    yield {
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

    monkeypatch.setattr(stream_orchestrator, "acomplete", fake_acomplete)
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
            stream_state=StreamState(),
            storage=patch_thread_storage,
            store_thread=False,
        )
    ]

    return items, executed_arguments


@pytest.mark.asyncio
async def test_stream_with_tools_consumes_async_iterator_response(
    patch_registry, patch_thread_storage, monkeypatch
):
    patch_registry({"t-stream": []})

    async def fake_acomplete(**kwargs):
        assert kwargs["stream"] is True
        return fake_assistant_stream()

    monkeypatch.setattr(stream_orchestrator, "acomplete", fake_acomplete)

    items = [
        item
        async for item in stream_with_tools(
            model="test-model",
            thread_id="t-stream",
            messages=[],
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
        yield {"choices": [{"delta": {"content": "\n\n"}}]}
        if has_text:
            yield {"choices": [{"delta": {"content": "Let"}}]}
            yield {"choices": [{"delta": {"content": " "}}]}
        yield {
            "choices": [
                {
                    "delta": {
                        "content": "me check." if has_text else "\t",
                        "tool_calls": [
                            dict(call, index=i) for i, call in enumerate(calls)
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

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

    monkeypatch.setattr(stream_orchestrator, "acomplete", fake_acomplete)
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
        yield {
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
        for i, chunk in enumerate(arg_chunks):
            yield {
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

    async def fake_acomplete(**kwargs):
        return streamed_tool_call()

    executed_arguments = None

    async def fake_run_tool_via_mcp(**kwargs):
        nonlocal executed_arguments
        executed_arguments = kwargs["arguments_json"]
        return json.dumps({"structuredContent": {"stdout": "ok"}})

    monkeypatch.setattr(stream_orchestrator, "acomplete", fake_acomplete)
    monkeypatch.setattr(stream_orchestrator, "run_tool_via_mcp", fake_run_tool_via_mcp)

    items = [
        item
        async for item in stream_with_tools(
            model="gpt-4.1",
            thread_id=thread_id,
            messages=[],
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

    monkeypatch.setattr(stream_orchestrator, "acomplete", fake_acomplete)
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

    monkeypatch.setattr(stream_orchestrator, "acomplete", fake_acomplete)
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
