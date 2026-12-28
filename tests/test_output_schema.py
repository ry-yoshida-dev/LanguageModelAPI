from collections.abc import Mapping

import pytest
from conftest import OpenModel
from service import Service
from service_events import reply_events, responses_api_output

from language_model_api import Backend, Message, Reply, StopReason
from language_model_api.backends.responses_api.strict_schema import strict_schema

QUESTION = [Message.user("Which city?")]
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "area": {"type": "number", "default": 1.0}},
    "required": ["city"],
}
CLOSED = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "area": {"type": "number"}},
    "required": ["city", "area"],
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    ("backend", "field", "value"),
    [
        (
            Backend.GEMINI,
            "response_format",
            {"type": "text", "mime_type": "application/json", "schema": SCHEMA},
        ),
        *(
            (
                backend,
                "text",
                {"format": {"type": "json_schema", "name": "reply", "schema": CLOSED, "strict": True}},
            )
            for backend in (Backend.GPT, Backend.GROK)
        ),
    ],
)
def test_schema_sent(
    backend: Backend, field: str, value: Mapping[str, object], service: Service, open_model: OpenModel
) -> None:
    service.events = reply_events(backend)
    open_model(backend, None).reply(QUESTION, output_schema=SCHEMA)
    assert service.requests[0][field] == value


def test_schema_sent_to_claude(service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(Backend.CLAUDE)
    open_model(Backend.CLAUDE, None).reply(QUESTION, output_schema=SCHEMA)
    config = service.requests[0]["output_config"]
    assert isinstance(config, dict)
    assert config["format"]["type"] == "json_schema"
    assert config["format"]["schema"]["required"] == ["city"]
    assert config["format"]["schema"]["additionalProperties"] is False


def test_json_follows_comments(service: Service, open_model: OpenModel) -> None:
    service.events = responses_api_output(
        *(
            {
                "id": f"msg_{number}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
            for number, text in enumerate(["Let me see.", '{"city": "Kyoto"}'])
        )
    )
    assert open_model(Backend.GPT, None).reply(QUESTION, output_schema=SCHEMA).json() == {"city": "Kyoto"}


@pytest.mark.parametrize(
    ("text", "stop_reason"), [('{"city": "Ky', StopReason.TRUNCATED), ("Kyoto", StopReason.COMPLETED)]
)
def test_no_json(text: str, stop_reason: StopReason) -> None:
    reply = Reply(message=Message.assistant(text), stop_reason=stop_reason, usage=None, model="m")
    with pytest.raises(ValueError, match=r"no whole JSON|Expecting value"):
        reply.json()


def test_strict_schema_reaches_every_object() -> None:
    schema = {
        "$defs": {"City": SCHEMA},
        "type": "object",
        "properties": {
            # A property may be called like a keyword.
            "default": {"type": "string"},
            "home": {"$ref": "#/$defs/City", "description": "Where."},
            "cities": {"type": "array", "items": SCHEMA},
            "work": {"anyOf": [SCHEMA, {"type": "null"}], "default": None},
        },
    }
    assert strict_schema(schema) == {
        "$defs": {"City": CLOSED},
        "type": "object",
        "properties": {
            "default": {"type": "string"},
            "home": {"$ref": "#/$defs/City"},
            "cities": {"type": "array", "items": CLOSED},
            "work": {"anyOf": [CLOSED, {"type": "null"}]},
        },
        "required": ["default", "home", "cities", "work"],
        "additionalProperties": False,
    }
