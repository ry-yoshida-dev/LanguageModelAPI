import asyncio

import pytest
from conftest import OpenModel
from service import Json, Service
from service_events import PIECES, reply_events

from language_model_api import (
    ApiError,
    AuthenticationError,
    Backend,
    Effort,
    LanguageModel,
    Message,
    RateLimitError,
    Reply,
    RequestError,
    ServiceError,
    StopReason,
    Text,
    TokenUsage,
)

QUESTION = [Message.user("Hi")]
CONVERSATION = [Message.user("Hi"), Message.assistant("Yes?"), Message.user("Bye")]

every_backend = pytest.mark.parametrize("backend", list(Backend))
sync_and_async = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def ask(model: LanguageModel, is_async: bool) -> Reply:
    return asyncio.run(model.reply_async(QUESTION)) if is_async else model.reply(QUESTION)


@every_backend
@sync_and_async
def test_reply_is_alike_for_every_backend(
    backend: Backend, is_async: bool, service: Service, open_model: OpenModel
) -> None:
    service.events = reply_events(backend)
    reply = ask(open_model(backend, None), is_async)
    assert reply.text == "Hello world"
    assert reply.stop_reason is StopReason.COMPLETED
    assert reply.usage == TokenUsage(input_tokens=10, output_tokens=7)
    assert reply.model == "served-model"


@every_backend
def test_stream_yields_pieces_and_keeps_the_reply(backend: Backend, service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(backend)
    with open_model(backend, None).stream(QUESTION) as stream:
        assert not service.requests
        assert tuple(stream) == PIECES
        assert stream.read_to_end().text == "Hello world"
        assert stream.read_to_end().text == "Hello world"


@every_backend
def test_closed_stream_has_no_reply(backend: Backend, service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(backend)
    with open_model(backend, None).stream(QUESTION) as stream:
        assert next(stream) == PIECES[0]
    with pytest.raises(RuntimeError, match="before the reply"):
        stream.read_to_end()


@every_backend
def test_async_stream(backend: Backend, service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(backend)

    async def read() -> None:
        model = open_model(backend, None)
        async with model.stream_async(QUESTION) as stream:
            assert not service.requests
            assert tuple([piece async for piece in stream]) == PIECES
            assert (await stream.read_to_end()).text == "Hello world"
        async with model.stream_async(QUESTION) as stream:
            assert await anext(stream) == PIECES[0]
        with pytest.raises(RuntimeError, match="before the reply"):
            await stream.read_to_end()

    asyncio.run(read())


@every_backend
def test_async_requests_run_together(backend: Backend, service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(backend)

    async def ask_all() -> list[Reply]:
        model = open_model(backend, None)
        return await asyncio.gather(*(model.reply_async(QUESTION) for _ in range(5)))

    assert [reply.text for reply in asyncio.run(ask_all())] == ["Hello world"] * 5


@every_backend
@pytest.mark.parametrize("stop_reason", [StopReason.TRUNCATED, StopReason.REFUSED, StopReason.OTHER])
def test_stop_reasons(backend: Backend, stop_reason: StopReason, service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(backend, stop_reason)
    assert open_model(backend, None).reply(QUESTION).stop_reason is stop_reason


@every_backend
@sync_and_async
def test_broken_off_reply_is_an_error(
    backend: Backend, is_async: bool, service: Service, open_model: OpenModel
) -> None:
    service.events = reply_events(backend)[:-2]
    with pytest.raises(ServiceError):
        ask(open_model(backend, None), is_async)


@every_backend
@sync_and_async
@pytest.mark.parametrize(
    ("status_code", "error"),
    [
        (400, RequestError),
        (401, AuthenticationError),
        (403, AuthenticationError),
        (404, RequestError),
        (408, ServiceError),
        (429, RateLimitError),
        (500, ServiceError),
        (503, ServiceError),
    ],
)
def test_http_errors(
    backend: Backend,
    status_code: int,
    error: type[ApiError],
    is_async: bool,
    service: Service,
    open_model: OpenModel,
) -> None:
    service.status_code = status_code
    service.error = {"error": {"code": "some_code", "message": "Some message."}}
    with pytest.raises(error, match="Some message") as raised:
        ask(open_model(backend, None), is_async)
    assert raised.value.__cause__ is not None


@pytest.mark.parametrize(
    ("backend", "body"),
    [
        (Backend.GEMINI, {"error": {"code": 400, "details": [{"reason": "API_KEY_INVALID"}]}}),
        (Backend.GROK, {"code": "invalid-argument", "error": "Incorrect API key provided."}),
    ],
)
def test_wrong_key_reported_as_bad_request(
    backend: Backend, body: Json, service: Service, open_model: OpenModel
) -> None:
    service.status_code = 400
    service.error = body
    with pytest.raises(AuthenticationError):
        open_model(backend, None).reply(QUESTION)


@sync_and_async
def test_input_blocked_by_gemini_is_a_refusal(is_async: bool, service: Service, open_model: OpenModel) -> None:
    service.status_code = 400
    service.error = {"error": {"code": "prohibited_content", "message": "Input blocked: ..."}}
    reply = ask(open_model(Backend.GEMINI, None), is_async)
    assert (reply.text, reply.stop_reason, reply.usage) == ("", StopReason.REFUSED, None)


@pytest.mark.parametrize("backend", [Backend.GPT, Backend.GROK])
def test_failure_while_replying(backend: Backend, service: Service, open_model: OpenModel) -> None:
    failed = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "served-model",
        "status": "failed",
        "error": {"code": "rate_limit_exceeded", "message": "Slow down."},
        "output": [],
    }
    service.events = [{"type": "response.failed", "response": failed, "sequence_number": 0}]
    with pytest.raises(RateLimitError, match="Slow down"):
        open_model(backend, None).reply(QUESTION)


def test_continued_gemini_reply_is_one(service: Service, open_model: OpenModel) -> None:
    first = {
        "event_type": "interaction.completed",
        "interaction": {
            "id": "int_0",
            "status": "requires_continuation",
            "usage": {"total_input_tokens": 1, "total_output_tokens": 1},
        },
    }
    service.events = [
        {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
        {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "Oh, "}},
        first,
        *reply_events(Backend.GEMINI),
    ]
    reply = open_model(Backend.GEMINI, None).reply(QUESTION)
    assert reply.stop_reason is StopReason.COMPLETED
    assert reply.usage == TokenUsage(input_tokens=11, output_tokens=8)
    assert reply.message.contents == (Text("Oh, Hello world"),)


def test_claude_request(service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(Backend.CLAUDE)
    open_model(Backend.CLAUDE, Effort.MAX).reply(CONVERSATION, "Be kind.")
    assert service.requests == [
        {
            "model": "asked-model",
            "max_tokens": 100,
            "system": "Be kind.",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Yes?"}]},
                {"role": "user", "content": [{"type": "text", "text": "Bye"}]},
            ],
            "output_config": {"effort": "max"},
            "stream": True,
        }
    ]


def test_gemini_request(service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(Backend.GEMINI)
    open_model(Backend.GEMINI, Effort.LOW).reply(CONVERSATION, "Be kind.")
    assert service.requests == [
        {
            "model": "asked-model",
            "system_instruction": "Be kind.",
            "input": [
                {"type": "user_input", "content": [{"type": "text", "text": "Hi"}]},
                {"type": "model_output", "content": [{"type": "text", "text": "Yes?"}]},
                {"type": "user_input", "content": [{"type": "text", "text": "Bye"}]},
            ],
            "generation_config": {"max_output_tokens": 100, "thinking_level": "low"},
            "store": False,
            "stream": True,
        }
    ]


@pytest.mark.parametrize("backend", [Backend.GPT, Backend.GROK])
def test_responses_api_request(backend: Backend, service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(backend)
    open_model(backend, Effort.HIGH).reply(CONVERSATION, "Be kind.")
    assert service.requests == [
        {
            "model": "asked-model",
            "max_output_tokens": 100,
            "instructions": "Be kind.",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
                {"role": "assistant", "content": "Yes?"},
                {"role": "user", "content": [{"type": "input_text", "text": "Bye"}]},
            ],
            "reasoning": {"effort": "high"},
            "include": ["reasoning.encrypted_content"],
            "store": False,
            "stream": True,
        }
    ]


@every_backend
def test_what_is_not_set_is_not_sent(backend: Backend, service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(backend)
    open_model(backend, None).reply(QUESTION)
    optional = {
        "system",
        "system_instruction",
        "instructions",
        "output_config",
        "reasoning",
        "tools",
        "text",
        "response_format",
    }
    assert optional.isdisjoint(service.requests[0])


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [Message.assistant("Hi")],
        [Message.user("Hi"), Message.assistant("Yes?")],
        [Message.user("Hi"), Message.user()],
    ],
)
def test_refused_conversations(messages: list[Message], open_model: OpenModel) -> None:
    with pytest.raises(ValueError, match="messages must"):
        open_model(Backend.CLAUDE, None).stream(messages)
