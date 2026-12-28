from json import JSONDecodeError, loads
from typing import cast

from openai.types.responses import Response, ResponseFunctionToolCall, ResponseStreamEvent

from ...conversation import Content, Message, ModelOutput, Role, Text, ToolCall
from ...errors import ApiError, RateLimitError, ServiceError
from ...replies import Reply, StopReason, TokenUsage
from ...settings import LanguageModelSettings


class ResponseEventReader:
    """
    Reads the events of one response of the Responses API.
    """

    def __init__(self, settings: LanguageModelSettings) -> None:
        self._settings: LanguageModelSettings = settings
        self._response: Response | None = None

    def read(self, event: ResponseStreamEvent) -> str | None:
        """
        Read the next event.

        Returns
        -------
        str | None
            Text the event brings, if any.

        Raises
        ------
        ApiError
            If the event is a failure.
        """
        match event.type:
            case "response.output_text.delta":
                return event.delta
            case "response.completed" | "response.incomplete":
                self._response = event.response
            case "response.failed":
                raise self._failure(event.response)
            case "error":
                raise ServiceError(event.message)
            case _:
                pass
        return None

    def reply(self) -> Reply:
        """
        Put the reply together once all events are read.

        Returns
        -------
        Reply
            The reply.

        Raises
        ------
        ServiceError
            If the events ended too early, or a tool call is no JSON.
        """
        response: Response | None = self._response
        if response is None:
            raise ServiceError("The reply broke off.")
        stop_reason: StopReason = self._stop_reason(response)
        is_whole: bool = stop_reason in (StopReason.COMPLETED, StopReason.TOOL_CALLS)
        contents: list[Content] = []
        for item in response.output:
            if item.type == "message":
                text: str = "".join(part.text for part in item.content if part.type == "output_text")
                if text.strip():
                    contents.append(Text(text))
            elif item.type == "function_call" and is_whole:
                contents.append(self._tool_call(item))
        items = tuple(item.model_dump(mode="json", by_alias=True, exclude_unset=True) for item in response.output)
        return Reply(
            message=Message(
                Role.ASSISTANT,
                tuple(contents),
                ModelOutput(self._settings.backend, self._settings.model, items) if is_whole else None,
            ),
            stop_reason=stop_reason,
            usage=None
            if response.usage is None
            else TokenUsage(
                input_tokens=response.usage.input_tokens,
                # The total holds the thinking whether or not the service counts it as output.
                output_tokens=response.usage.total_tokens - response.usage.input_tokens,
            ),
            model=response.model,
        )

    @staticmethod
    def _tool_call(item: ResponseFunctionToolCall) -> ToolCall:
        try:
            arguments: object = loads(item.arguments)
        except JSONDecodeError as error:
            raise ServiceError(f"The arguments of a call of {item.name} are no JSON.") from error
        if not isinstance(arguments, dict):
            raise ServiceError(f"The arguments of a call of {item.name} are no JSON object.")
        return ToolCall(item.call_id, item.name, cast("dict[str, object]", arguments))

    @staticmethod
    def _failure(response: Response) -> ApiError:
        if response.error is None:
            return ServiceError("The reply failed without a reason.")
        message: str = f"{response.error.code}: {response.error.message}"
        return RateLimitError(message) if response.error.code == "rate_limit_exceeded" else ServiceError(message)

    @staticmethod
    def _stop_reason(response: Response) -> StopReason:
        if response.incomplete_details is not None:
            match response.incomplete_details.reason:
                case "max_output_tokens":
                    return StopReason.TRUNCATED
                case "content_filter":
                    return StopReason.REFUSED
                case _:
                    return StopReason.OTHER
        if any(part.type == "refusal" for item in response.output if item.type == "message" for part in item.content):
            return StopReason.REFUSED
        if any(item.type == "function_call" for item in response.output):
            return StopReason.TOOL_CALLS
        return StopReason.COMPLETED
