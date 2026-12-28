from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from google.genai.interactions import (
    ContentParam,
    CreateModelInteractionParam,
    GenerationConfigParam,
    ModelParam,
    StepParam,
    ThinkingLevel,
)

from ...conversation import Document, Image, Message, Request, Role, Text, ToolCall, ToolResult
from ...settings import LanguageModelSettings


@dataclass(frozen=True)
class GeminiRequestWriter:
    """
    Writes requests in the format of the Interactions API.

    Attributes
    ----------
    settings : LanguageModelSettings
        Model the requests go to.
    """

    settings: LanguageModelSettings

    def write(self, request: Request) -> CreateModelInteractionParam:
        """
        Write a request.
        """
        generation: GenerationConfigParam = {"max_output_tokens": self.settings.max_output_tokens}
        if self.settings.effort is not None:
            generation["thinking_level"] = cast(ThinkingLevel, self.settings.effort.value)
        interaction: CreateModelInteractionParam = {
            "model": cast(ModelParam, self.settings.model),
            "input": [step for message in request.messages for step in self._steps(message)],
            "generation_config": generation,
            # Kept by Google otherwise, for features that are not used here.
            "store": False,
            "stream": True,
        }
        if request.system_prompt is not None:
            interaction["system_instruction"] = request.system_prompt
        if request.tools:
            interaction["tools"] = [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": dict(tool.parameters),
                }
                for tool in request.tools
            ]
        if request.output_schema is not None:
            interaction["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": dict(request.output_schema),
            }
        return interaction

    def _steps(self, message: Message) -> Sequence[StepParam]:
        output = message.model_output
        if output is not None and (output.backend, output.model) == (self.settings.backend, self.settings.model):
            return cast("list[StepParam]", list(output.items))
        steps: list[StepParam] = []
        # Calls and results are steps of their own; the rest of a message stays together behind them.
        parts: list[ContentParam] = []
        for content in message.contents:
            match content:
                case Text() if message.role is Role.ASSISTANT:
                    steps.append({"type": "model_output", "content": [{"type": "text", "text": content.text}]})
                case Text():
                    parts.append({"type": "text", "text": content.text})
                case Image():
                    parts.append({"type": "image", "mime_type": content.format.value, "data": content.base64})
                case Document():
                    parts.append({"type": "document", "mime_type": "application/pdf", "data": content.base64})
                case ToolCall():
                    steps.append(
                        {
                            "type": "function_call",
                            "id": content.id,
                            "name": content.name,
                            "arguments": dict(content.arguments),
                        }
                    )
                case ToolResult():
                    steps.append(
                        {
                            "type": "function_result",
                            "call_id": content.call.id,
                            "name": content.call.name,
                            "result": content.text,
                            "is_error": content.is_error,
                        }
                    )
        if parts:
            steps.append({"type": "user_input", "content": parts})
        return steps
