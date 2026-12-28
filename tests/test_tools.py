import asyncio
from collections.abc import Mapping

import pytest
from conftest import OpenModel
from service import Service
from service_events import reply_events, tool_call_events

from language_model_api import (
    Backend,
    Image,
    LanguageModelLoader,
    LanguageModelSettings,
    Message,
    ServiceError,
    StopReason,
    Tool,
    ToolCall,
    ToolResult,
)

PARAMETERS = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
WEATHER = Tool("weather", "Look up the weather of a city.", PARAMETERS)
QUESTION = Message.user("How is Kyoto?")
CALL = ToolCall("call_1", "weather", {"city": "Kyoto"})
PNG = Image(b"\x89PNG\r\n\x1a\n")

every_backend = pytest.mark.parametrize("backend", list(Backend))


@every_backend
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_tool_calls_are_alike(backend: Backend, is_async: bool, service: Service, open_model: OpenModel) -> None:
    service.events = tool_call_events(backend)
    model = open_model(backend, None)
    reply = (
        asyncio.run(model.reply_async([QUESTION], tools=[WEATHER]))
        if is_async
        else model.reply([QUESTION], tools=[WEATHER])
    )
    assert reply.stop_reason is StopReason.TOOL_CALLS
    assert reply.tool_calls == (CALL,)
    assert reply.text == ""


@pytest.mark.parametrize(
    ("backend", "tool"),
    [
        (Backend.CLAUDE, {"input_schema": PARAMETERS}),
        (Backend.GEMINI, {"type": "function", "parameters": PARAMETERS}),
        (Backend.GPT, {"type": "function", "parameters": PARAMETERS, "strict": False}),
        (Backend.GROK, {"type": "function", "parameters": PARAMETERS, "strict": False}),
    ],
)
def test_tools_sent(backend: Backend, tool: Mapping[str, object], service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(backend)
    open_model(backend, None).reply([QUESTION], tools=[WEATHER])
    assert service.requests[0]["tools"] == [{"name": WEATHER.name, "description": WEATHER.description, **tool}]


def test_results_for_claude(service: Service, open_model: OpenModel) -> None:
    service.events = tool_call_events(Backend.CLAUDE)
    model = open_model(Backend.CLAUDE, None)
    reply = model.reply([QUESTION], tools=[WEATHER])
    answers = Message.user("Here:", ToolResult(CALL, "No station.", is_error=True))
    conversation = [QUESTION, reply.message, answers]
    service.events = reply_events(Backend.CLAUDE)
    end = model.reply(conversation, tools=[WEATHER])
    call = {"type": "tool_use", "id": "call_1", "name": "weather", "input": {"city": "Kyoto"}}
    messages = service.requests[1]["messages"]
    assert isinstance(messages, list)
    assert messages[1:] == [
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "abc"}, call]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "No station.", "is_error": True},
                {"type": "text", "text": "Here:"},
            ],
        },
    ]
    # The next turn does without the thinking, so what comes before it may change.
    model.reply([*conversation, end.message, Message.user("Thanks.")], "Be kind.", tools=[WEATHER])
    messages = service.requests[2]["messages"]
    assert isinstance(messages, list)
    assert messages[1] == {"role": "assistant", "content": [call]}
    assert messages[3] == {"role": "assistant", "content": [{"type": "text", "text": "Hello world"}]}


def test_results_for_gemini(service: Service, open_model: OpenModel) -> None:
    service.events = tool_call_events(Backend.GEMINI)
    model = open_model(Backend.GEMINI, None)
    reply = model.reply([QUESTION], tools=[WEATHER])
    model.stream([QUESTION, reply.message, Message.user(ToolResult(CALL, "Sunny"), PNG)], tools=[WEATHER]).read_to_end()
    steps = service.requests[1]["input"]
    assert isinstance(steps, list)
    assert steps[1:] == [
        {"type": "thought", "signature": "YWJj"},
        {"type": "function_call", "id": "call_1", "name": "weather", "arguments": {"city": "Kyoto"}},
        {"type": "function_result", "call_id": "call_1", "name": "weather", "result": "Sunny", "is_error": False},
        {"type": "user_input", "content": [{"type": "image", "mime_type": "image/png", "data": PNG.base64}]},
    ]


@pytest.mark.parametrize("backend", [Backend.GPT, Backend.GROK])
def test_results_for_responses_api(backend: Backend, service: Service, open_model: OpenModel) -> None:
    service.events = tool_call_events(backend)
    model = open_model(backend, None)
    reply = model.reply([QUESTION], tools=[WEATHER])
    model.reply([QUESTION, reply.message, Message.user(ToolResult(CALL, "No station.", is_error=True))])
    items = service.requests[1]["input"]
    assert isinstance(items, list)
    assert items[1:] == [
        {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "abc"},
        {
            "id": "fc_1",
            "type": "function_call",
            "call_id": "call_1",
            "name": "weather",
            "arguments": '{"city": "Kyoto"}',
            "status": "completed",
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "Error: No station."},
    ]


@every_backend
@pytest.mark.parametrize("other", list(Backend))
def test_other_models_get_no_thinking(
    backend: Backend, other: Backend, service: Service, open_model: OpenModel
) -> None:
    service.events = tool_call_events(backend)
    reply = open_model(backend, None).reply([QUESTION], tools=[WEATHER])
    settings = LanguageModelSettings(backend=other, model="other-model", max_retries=0)
    service.events = reply_events(other)
    LanguageModelLoader.load(settings, api_key="test-key").reply(
        [QUESTION, reply.message, Message.user(ToolResult(CALL, "Sunny"))], tools=[WEATHER]
    )
    sent = str(service.requests[1].get("input") or service.requests[1]["messages"])
    assert "Kyoto" in sent
    assert "Sunny" in sent
    assert not any(word in sent for word in ("thinking", "thought", "reasoning"))


@every_backend
@pytest.mark.parametrize("arguments", ['{"city": Kyoto]', '["Kyoto"]'])
def test_broken_arguments(backend: Backend, arguments: str, service: Service, open_model: OpenModel) -> None:
    service.events = tool_call_events(backend, arguments)
    with pytest.raises(ServiceError):
        open_model(backend, None).reply([QUESTION], tools=[WEATHER])


def test_truncated_call_is_not_offered(service: Service, open_model: OpenModel) -> None:
    *events, end, stop = tool_call_events(Backend.CLAUDE, '{"city": "Ky')
    service.events = [*events, {**end, "delta": {"stop_reason": "max_tokens", "stop_sequence": None}}, stop]
    reply = open_model(Backend.CLAUDE, None).reply([QUESTION], tools=[WEATHER])
    assert reply.stop_reason is StopReason.TRUNCATED
    assert not reply.tool_calls


def test_invalid_tools() -> None:
    with pytest.raises(ValueError, match="name"):
        Tool(" ", "", PARAMETERS)
    with pytest.raises(ValueError, match="object"):
        Tool("weather", "", {"type": "string"})
