"""What the events of one service mean, beyond the replies that are alike everywhere."""

import pytest
from conftest import OpenModel
from service import Json, Service
from service_events import reply_events, responses_api_output, tool_call_events

from language_model_api import (
    Backend,
    Message,
    RateLimitError,
    ServiceError,
    StopReason,
    TokenUsage,
    Tool,
    ToolCall,
    ToolResult,
)

QUESTION = Message.user("How is Kyoto?")
WEATHER = Tool("weather", "Look up the weather of a city.", {"type": "object", "properties": {}})

responses_api = pytest.mark.parametrize("backend", [Backend.GPT, Backend.GROK])


def gemini_end(status: str) -> Json:
    return {"event_type": "interaction.completed", "interaction": {"id": "int_1", "status": status}}


class TestClaude:
    @pytest.mark.parametrize(
        ("reason", "stop_reason"),
        [("stop_sequence", StopReason.COMPLETED), ("model_context_window_exceeded", StopReason.TRUNCATED)],
    )
    def test_further_ends(self, reason: str, stop_reason: StopReason, service: Service, open_model: OpenModel) -> None:
        *events, end, stop = reply_events(Backend.CLAUDE)
        service.events = [*events, {**end, "delta": {"stop_reason": reason, "stop_sequence": None}}, stop]
        assert open_model(Backend.CLAUDE, None).reply([QUESTION]).stop_reason is stop_reason

    def test_input_counts_what_the_cache_read_and_wrote(self, service: Service, open_model: OpenModel) -> None:
        start, *events = reply_events(Backend.CLAUDE)
        message = start["message"]
        assert isinstance(message, dict)
        usage = {
            "input_tokens": 1,
            "cache_read_input_tokens": 20,
            "cache_creation_input_tokens": 300,
            "output_tokens": 1,
        }
        service.events = [{**start, "message": {**message, "usage": usage}}, *events]
        reply = open_model(Backend.CLAUDE, None).reply([QUESTION])
        assert reply.usage == TokenUsage(input_tokens=321, output_tokens=7)


class TestGemini:
    @pytest.mark.parametrize(
        "code",
        [
            "safety",
            "jailbreak",
            "recitation",
            "language",
            "prohibited_content",
            "spii",
            "blocklist",
            "content_blocked",
        ],
    )
    def test_block_while_replying_keeps_the_text_before(
        self, code: str, service: Service, open_model: OpenModel
    ) -> None:
        block = {"event_type": "error", "error": {"code": code, "message": "Blocked."}}
        service.events = [*reply_events(Backend.GEMINI)[:3], block]
        reply = open_model(Backend.GEMINI, None).reply([QUESTION])
        assert (reply.text, reply.stop_reason) == ("Hello", StopReason.REFUSED)
        assert reply.message.model_output is None

    @pytest.mark.parametrize(
        ("code", "error"),
        [
            ("rate_limit_exceeded", RateLimitError),
            ("quota_exceeded", RateLimitError),
            ("too_many_requests", RateLimitError),
            ("internal_error", ServiceError),
        ],
    )
    def test_failure_while_replying(
        self, code: str, error: type[Exception], service: Service, open_model: OpenModel
    ) -> None:
        failure = {"event_type": "error", "error": {"code": code, "message": "Try later."}}
        service.events = [*reply_events(Backend.GEMINI)[:3], failure]
        with pytest.raises(error, match=f"{code}: Try later"):
            open_model(Backend.GEMINI, None).reply([QUESTION])

    def test_failure_without_a_reason(self, service: Service, open_model: OpenModel) -> None:
        service.events = [gemini_end("failed")]
        with pytest.raises(ServiceError, match="without a reason"):
            open_model(Backend.GEMINI, None).reply([QUESTION])

    def test_arguments_sent_at_once(self, service: Service, open_model: OpenModel) -> None:
        call = {"type": "function_call", "id": "call_1", "name": "weather", "arguments": {"city": "Kyoto"}}
        service.events = [{"event_type": "step.start", "index": 0, "step": call}, gemini_end("requires_action")]
        reply = open_model(Backend.GEMINI, None).reply([QUESTION], tools=[WEATHER])
        assert reply.tool_calls == (ToolCall("call_1", "weather", {"city": "Kyoto"}),)

    def test_steps_sent_back_hold_the_text_but_no_empty_step(self, service: Service, open_model: OpenModel) -> None:
        created, *call_events = tool_call_events(Backend.GEMINI)
        service.events = [
            created,
            {"event_type": "step.start", "index": 7, "step": {"type": "thought"}},
            {"event_type": "step.start", "index": 8, "step": {"type": "model_output"}},
            {"event_type": "step.delta", "index": 8, "delta": {"type": "text", "text": "Let me look."}},
            *call_events,
        ]
        model = open_model(Backend.GEMINI, None)
        reply = model.reply([QUESTION], tools=[WEATHER])
        assert reply.text == "Let me look."
        result = Message.user(ToolResult(reply.tool_calls[0], "Sunny"))
        model.reply([QUESTION, reply.message, result], tools=[WEATHER])
        steps = service.requests[1]["input"]
        assert isinstance(steps, list)
        assert steps[1:4] == [
            {"type": "model_output", "content": [{"type": "text", "text": "Let me look."}]},
            {"type": "thought", "signature": "YWJj"},
            {"type": "function_call", "id": "call_1", "name": "weather", "arguments": {"city": "Kyoto"}},
        ]

    def test_steps_of_other_kinds_are_passed_over(self, service: Service, open_model: OpenModel) -> None:
        search = {"type": "google_search_call", "id": "search_1", "arguments": {"queries": ["Kyoto"]}}
        created, *events = reply_events(Backend.GEMINI)
        service.events = [
            created,
            {"event_type": "step.start", "index": 5, "step": search},
            {"event_type": "step.delta", "index": 5, "delta": {"type": "text", "text": "Not for the reader."}},
            *events,
        ]
        assert open_model(Backend.GEMINI, None).reply([QUESTION]).text == "Hello world"


class TestResponsesApi:
    @responses_api
    def test_error_event(self, backend: Backend, service: Service, open_model: OpenModel) -> None:
        service.events = [{"type": "error", "code": "server_error", "message": "Out of order.", "sequence_number": 0}]
        with pytest.raises(ServiceError, match="Out of order"):
            open_model(backend, None).reply([QUESTION])

    @responses_api
    @pytest.mark.parametrize("error", [None, {"code": "server_error", "message": "Out of order."}])
    def test_failure_other_than_the_rate_limit(
        self, error: Json | None, backend: Backend, service: Service, open_model: OpenModel
    ) -> None:
        (end,) = responses_api_output()
        response = end["response"]
        assert isinstance(response, dict)
        failed = {**response, "status": "failed", "error": error}
        service.events = [{"type": "response.failed", "response": failed, "sequence_number": 0}]
        with pytest.raises(ServiceError, match="without a reason" if error is None else "server_error: Out of order"):
            open_model(backend, None).reply([QUESTION])

    @responses_api
    def test_refusal_of_a_completed_response(self, backend: Backend, service: Service, open_model: OpenModel) -> None:
        refusal = {"type": "refusal", "refusal": "I cannot help with that."}
        service.events = responses_api_output(
            {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "content": [refusal]}
        )
        reply = open_model(backend, None).reply([QUESTION])
        assert (reply.stop_reason, reply.message.contents) == (StopReason.REFUSED, ())

    @responses_api
    def test_events_of_no_interest_are_passed_over(
        self, backend: Backend, service: Service, open_model: OpenModel
    ) -> None:
        (end,) = responses_api_output()
        created = {"type": "response.created", "response": end["response"], "sequence_number": 0}
        service.events = [created, *reply_events(backend)]
        assert open_model(backend, None).reply([QUESTION]).text == "Hello world"
