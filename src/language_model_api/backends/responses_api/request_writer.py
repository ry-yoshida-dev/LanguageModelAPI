from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from json import dumps
from typing import cast

import openai
from openai.types.responses import (
    EasyInputMessageParam,
    FunctionToolParam,
    ResponseInputFileParam,
    ResponseInputItemParam,
    ResponseInputMessageContentListParam,
    ResponseTextConfigParam,
)
from openai.types.shared_params import Reasoning

from ...conversation import Document, Image, Message, Request, Role, Text, ToolCall, ToolResult
from ...settings import LanguageModelSettings
from .strict_schema import strict_schema


@dataclass(frozen=True)
class ResponsesApiRequestWriter:
    """
    Writes requests in the format of the Responses API.

    Attributes
    ----------
    settings : LanguageModelSettings
        Model the requests go to.
    """

    settings: LanguageModelSettings

    def instructions(self, request: Request) -> str | openai.Omit:
        """
        Write the system prompt.
        """
        return openai.omit if request.system_prompt is None else request.system_prompt

    def tools(self, request: Request) -> Iterable[FunctionToolParam] | openai.Omit:
        """
        Write the tools.
        """
        if not request.tools:
            return openai.omit
        return [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": dict(tool.parameters),
                # Strict tools refuse schemas with optional arguments.
                "strict": False,
            }
            for tool in request.tools
        ]

    def text(self, request: Request) -> ResponseTextConfigParam | openai.Omit:
        """
        Write the output schema.
        """
        if request.output_schema is None:
            return openai.omit
        return {
            "format": {
                "type": "json_schema",
                "name": "reply",
                "schema": strict_schema(request.output_schema),
                "strict": True,
            }
        }

    def reasoning(self) -> Reasoning | openai.Omit:
        """
        Write the effort.
        """
        return openai.omit if self.settings.effort is None else {"effort": self.settings.effort.value}

    @staticmethod
    def documents(request: Request) -> list[Document]:
        """
        Collect the documents of the conversation, each once.
        """
        return list(
            dict.fromkeys(
                content for message in request.messages for content in message.contents if isinstance(content, Document)
            )
        )

    @staticmethod
    def inline_file(document: Document) -> ResponseInputFileParam:
        """
        Write a document into the request itself.
        """
        return {
            "type": "input_file",
            "filename": document.name,
            "file_data": f"data:{document.MEDIA_TYPE};base64,{document.base64}",
        }

    def input(self, request: Request, files: Mapping[Document, ResponseInputFileParam]) -> list[ResponseInputItemParam]:
        """
        Write the conversation, with each document as the file it was attached as.
        """
        return [item for message in request.messages for item in self._items(message, files)]

    def _items(
        self, message: Message, files: Mapping[Document, ResponseInputFileParam]
    ) -> Sequence[ResponseInputItemParam]:
        output = message.model_output
        if output is not None and (output.backend, output.model) == (self.settings.backend, self.settings.model):
            return cast("list[ResponseInputItemParam]", list(output.items))
        items: list[ResponseInputItemParam] = []
        # Calls and results are items of their own; the rest of a message stays together behind them.
        parts: ResponseInputMessageContentListParam = []
        for content in message.contents:
            match content:
                case Text() if message.role is Role.ASSISTANT:
                    items.append(EasyInputMessageParam(role="assistant", content=content.text))
                case Text():
                    parts.append({"type": "input_text", "text": content.text})
                case Image():
                    url: str = f"data:{content.format.value};base64,{content.base64}"
                    parts.append({"type": "input_image", "image_url": url, "detail": "auto"})
                case Document():
                    parts.append(files[content])
                case ToolCall():
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": content.id,
                            "name": content.name,
                            "arguments": dumps(dict(content.arguments), ensure_ascii=False),
                        }
                    )
                case ToolResult():
                    # The API has no mark for failures.
                    text: str = f"Error: {content.text}" if content.is_error else content.text
                    items.append({"type": "function_call_output", "call_id": content.call.id, "output": text})
        if parts:
            items.append(EasyInputMessageParam(role="user", content=parts))
        return items
