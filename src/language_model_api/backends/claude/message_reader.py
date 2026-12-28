from dataclasses import dataclass
from typing import cast

from anthropic.types import Message as ClaudeMessage

from ...conversation import Content, Message, ModelOutput, Role, Text, ToolCall
from ...errors import ServiceError
from ...replies import Reply, StopReason, TokenUsage
from ...settings import LanguageModelSettings


@dataclass(frozen=True)
class ClaudeMessageReader:
    """
    Reads whole messages of the Messages API.

    Attributes
    ----------
    settings : LanguageModelSettings
        Model the messages come from.
    """

    settings: LanguageModelSettings

    def read(self, message: ClaudeMessage) -> Reply:
        """
        Read a message.

        Raises
        ------
        ServiceError
            If the message is not whole, or the arguments of a tool call are no object.
        """
        stop_reason: StopReason = self._stop_reason(message)
        contents: list[Content] = []
        for block in message.content:
            if block.type == "text" and block.text.strip():
                contents.append(Text(block.text))
            elif block.type == "tool_use" and stop_reason is StopReason.TOOL_CALLS:
                # The SDK declares an object without checking what the model wrote.
                arguments = cast(object, block.input)
                if not isinstance(arguments, dict):
                    raise ServiceError(f"The arguments of a call of {block.name} are no JSON object.")
                contents.append(ToolCall(block.id, block.name, cast("dict[str, object]", arguments)))
        items = tuple(
            block.model_dump(mode="json", exclude_unset=True, exclude={"parsed_output"}) for block in message.content
        )
        return Reply(
            message=Message(
                Role.ASSISTANT,
                tuple(contents),
                ModelOutput(self.settings.backend, self.settings.model, items)
                if stop_reason is StopReason.TOOL_CALLS
                else None,
            ),
            stop_reason=stop_reason,
            usage=TokenUsage(
                input_tokens=message.usage.input_tokens
                + (message.usage.cache_creation_input_tokens or 0)
                + (message.usage.cache_read_input_tokens or 0),
                output_tokens=message.usage.output_tokens,
            ),
            model=message.model,
        )

    @staticmethod
    def _stop_reason(message: ClaudeMessage) -> StopReason:
        match message.stop_reason:
            case None:
                # The connection closed without an error before the reply ended.
                raise ServiceError("The reply broke off.")
            case "end_turn" | "stop_sequence":
                return StopReason.COMPLETED
            case "tool_use":
                return StopReason.TOOL_CALLS
            case "max_tokens" | "model_context_window_exceeded":
                return StopReason.TRUNCATED
            case "refusal":
                return StopReason.REFUSED
            case _:
                return StopReason.OTHER
