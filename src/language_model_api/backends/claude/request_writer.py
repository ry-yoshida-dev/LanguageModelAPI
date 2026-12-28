from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import anthropic
from anthropic.types import ContentBlockParam, MessageParam, OutputConfigParam, ToolParam

from ...conversation import Content, Document, Image, Message, Request, Role, Text, ToolCall, ToolResult
from ...settings import LanguageModelSettings


@dataclass(frozen=True)
class ClaudeRequestWriter:
    """
    Writes requests in the format of the Messages API.

    Attributes
    ----------
    settings : LanguageModelSettings
        Model the requests go to.
    """

    settings: LanguageModelSettings

    def system(self, request: Request) -> str | anthropic.Omit:
        """
        Write the system prompt.
        """
        return anthropic.omit if request.system_prompt is None else request.system_prompt

    def tools(self, request: Request) -> Iterable[ToolParam] | anthropic.Omit:
        """
        Write the tools.
        """
        if not request.tools:
            return anthropic.omit
        return [
            {"name": tool.name, "description": tool.description, "input_schema": dict(tool.parameters)}
            for tool in request.tools
        ]

    def output_config(self, request: Request) -> OutputConfigParam | anthropic.Omit:
        """
        Write the effort and the output schema.
        """
        config: OutputConfigParam = {}
        if self.settings.effort is not None:
            config["effort"] = self.settings.effort.value
        if request.output_schema is not None:
            config["format"] = {
                "type": "json_schema",
                "schema": anthropic.transform_schema(dict(request.output_schema)),
            }
        return config or anthropic.omit

    def messages(self, request: Request) -> list[MessageParam]:
        """
        Write the conversation.

        Thinking is sent back only for the tool calls being answered, where Claude needs it. It is refused once anything
        before it changes, which would keep callers from shortening a conversation or changing the system prompt.
        """
        turn_start: int = self._turn_start(request.messages)
        return [
            self._message(message, is_thinking_kept=index > turn_start)
            for index, message in enumerate(request.messages)
        ]

    @staticmethod
    def _turn_start(messages: Sequence[Message]) -> int:
        return max(
            index
            for index, message in enumerate(messages)
            if index == 0
            or (message.role is Role.USER and not any(isinstance(content, ToolResult) for content in message.contents))
        )

    def _message(self, message: Message, *, is_thinking_kept: bool) -> MessageParam:
        output = message.model_output
        if (
            is_thinking_kept
            and output is not None
            and (output.backend, output.model) == (self.settings.backend, self.settings.model)
        ):
            return {"role": "assistant", "content": cast("list[ContentBlockParam]", list(output.items))}
        # Results come first in a message, or the calls count as unanswered.
        contents: list[Content] = sorted(message.contents, key=lambda content: not isinstance(content, ToolResult))
        blocks: list[ContentBlockParam] = [self._block(content) for content in contents]
        match message.role:
            case Role.USER:
                return {"role": "user", "content": blocks}
            case Role.ASSISTANT:
                return {"role": "assistant", "content": blocks}

    @staticmethod
    def _block(content: Content) -> ContentBlockParam:
        match content:
            case Text():
                return {"type": "text", "text": content.text}
            case Image():
                return {
                    "type": "image",
                    "source": {"type": "base64", "media_type": content.format.value, "data": content.base64},
                }
            case Document():
                return {
                    "type": "document",
                    "source": {"type": "base64", "media_type": "application/pdf", "data": content.base64},
                    "title": content.name,
                }
            case ToolCall():
                arguments: Mapping[str, object] = content.arguments
                return {"type": "tool_use", "id": content.id, "name": content.name, "input": dict(arguments)}
            case ToolResult():
                return {
                    "type": "tool_result",
                    "tool_use_id": content.call.id,
                    "content": content.text,
                    "is_error": content.is_error,
                }
