"""Streams of the services saying "Hello world", as their API references describe them."""

from collections.abc import Sequence

from service import Json

from language_model_api import Backend, StopReason

PIECES = ("Hello", " world")


def reply_events(backend: Backend, stop_reason: StopReason = StopReason.COMPLETED) -> Sequence[Json]:
    """Every backend takes 10 input tokens and 7 output tokens, thinking included."""
    match backend:
        case Backend.CLAUDE:
            return _claude(stop_reason)
        case Backend.GEMINI:
            return _gemini(stop_reason)
        case Backend.GPT | Backend.GROK:
            return _responses_api(stop_reason)


def tool_call_events(backend: Backend, arguments: str = '{"city": "Kyoto"}') -> Sequence[Json]:
    """Every backend thinks, then calls the tool ``weather`` as ``call_1``."""
    halves = (arguments[:5], arguments[5:])
    match backend:
        case Backend.CLAUDE:
            start, *thinking = _claude(StopReason.COMPLETED)[:4]
            call = {"type": "tool_use", "id": "call_1", "name": "weather", "input": {}}
            return [
                start,
                *thinking,
                {"type": "content_block_start", "index": 1, "content_block": call},
                *(
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "input_json_delta", "partial_json": half},
                    }
                    for half in halves
                ),
                {"type": "content_block_stop", "index": 1},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                    "usage": {"output_tokens": 7},
                },
                {"type": "message_stop"},
            ]
        case Backend.GEMINI:
            created, *_, completed = _gemini(StopReason.COMPLETED)
            call = {"type": "function_call", "id": "call_1", "name": "weather", "arguments": {}}
            interaction = {"id": "int_1", "model": "served-model", "status": "requires_action"}
            return [
                created,
                {"event_type": "step.start", "index": 0, "step": {"type": "thought"}},
                {
                    "event_type": "step.delta",
                    "index": 0,
                    "delta": {"type": "thought_signature", "signature": "YWJj"},
                },
                {"event_type": "step.start", "index": 1, "step": call},
                *(
                    {"event_type": "step.delta", "index": 1, "delta": {"type": "arguments_delta", "arguments": half}}
                    for half in halves
                ),
                {**completed, "interaction": interaction},
            ]
        case Backend.GPT | Backend.GROK:
            return responses_api_output(
                {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "abc"},
                {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "weather",
                    "arguments": arguments,
                    "status": "completed",
                },
            )


def responses_api_output(*items: Json) -> Sequence[Json]:
    """The end of a response made of the items."""
    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "served-model",
        "status": "completed",
        "output": items,
    }
    return [{"type": "response.completed", "response": response, "sequence_number": 0}]


def _claude(stop_reason: StopReason) -> Sequence[Json]:
    reasons = {
        StopReason.COMPLETED: "end_turn",
        StopReason.TRUNCATED: "max_tokens",
        StopReason.REFUSED: "refusal",
        StopReason.OTHER: "pause_turn",
    }
    message: Json = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "served-model",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 4, "cache_read_input_tokens": 6, "output_tokens": 1},
    }
    return [
        {"type": "message_start", "message": message},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "abc"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        *(
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": piece}}
            for piece in PIECES
        ),
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": reasons[stop_reason], "stop_sequence": None},
            "usage": {"output_tokens": 7},
        },
        {"type": "message_stop"},
    ]


def _gemini(stop_reason: StopReason) -> Sequence[Json]:
    if stop_reason is StopReason.REFUSED:
        return [{"event_type": "error", "error": {"code": "safety", "message": "Blocked."}}]
    statuses = {
        StopReason.COMPLETED: "completed",
        StopReason.TRUNCATED: "incomplete",
        StopReason.OTHER: "budget_exceeded",
    }
    interaction = {"id": "int_1", "model": "served-model"}
    usage = {"total_input_tokens": 10, "total_output_tokens": 2, "total_thought_tokens": 5}
    return [
        {"event_type": "interaction.created", "interaction": {**interaction, "status": "in_progress"}},
        {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
        *({"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": piece}} for piece in PIECES),
        {
            "event_type": "interaction.completed",
            "interaction": {**interaction, "status": statuses[stop_reason], "usage": usage},
        },
    ]


def _responses_api(stop_reason: StopReason) -> Sequence[Json]:
    incomplete_reasons = {
        StopReason.TRUNCATED: "max_output_tokens",
        StopReason.REFUSED: "content_filter",
        StopReason.OTHER: "steered",
    }
    status = "completed" if stop_reason is StopReason.COMPLETED else "incomplete"
    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "served-model",
        "status": status,
        "incomplete_details": {"reason": incomplete_reasons[stop_reason]} if status == "incomplete" else None,
        "error": None,
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": status,
                "content": [{"type": "output_text", "text": "".join(PIECES), "annotations": []}],
            }
        ],
        # 5 tokens of thinking that only the total counts, as a service may.
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 17},
    }
    return [
        *(
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": piece,
                "logprobs": [],
                "sequence_number": number,
            }
            for number, piece in enumerate(PIECES)
        ),
        {"type": f"response.{status}", "response": response, "sequence_number": len(PIECES)},
    ]
