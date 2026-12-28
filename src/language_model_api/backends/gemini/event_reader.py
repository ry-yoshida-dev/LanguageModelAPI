from json import JSONDecodeError, loads
from typing import cast

from google.genai.interactions import (
    ArgumentsDelta,
    FunctionCallStep,
    InteractionSSEEvent,
    ModelOutputStep,
    StepDelta,
    StepStart,
    TextContent,
    TextDelta,
    ThoughtSignatureDelta,
    ThoughtStep,
)

from ...conversation import Content, Message, ModelOutput, Role, Text, ToolCall
from ...errors import ApiError, RateLimitError, ServiceError
from ...replies import Reply, StopReason, TokenUsage
from ...settings import LanguageModelSettings
from .step import GeminiStep


class InteractionEventReader:
    """
    Reads the events of one reply of the Interactions API, which may be several interactions if it is long.
    """

    def __init__(self, settings: LanguageModelSettings) -> None:
        self._settings: LanguageModelSettings = settings
        self._steps: list[GeminiStep] = []
        # By index within the current interaction.
        self._open_steps: dict[int, GeminiStep] = {}
        self._stop_reason: StopReason | None = None
        self._model: str = settings.model
        self._usage: TokenUsage | None = None

    def read(self, event: InteractionSSEEvent) -> str | None:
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
        match event.event_type:
            case "step.start":
                return self._start(event)
            case "step.delta":
                return self._extend(event)
            case "interaction.completed":
                self._open_steps = {}
                self._stop_reason = self._read_status(event.interaction.status)
                self._model = event.interaction.model or self._model
                usage = event.interaction.usage
                if usage is not None:
                    earlier: TokenUsage = self._usage or TokenUsage(0, 0)
                    self._usage = TokenUsage(
                        input_tokens=earlier.input_tokens + (usage.total_input_tokens or 0),
                        output_tokens=earlier.output_tokens
                        + (usage.total_output_tokens or 0)
                        + (usage.total_thought_tokens or 0),
                    )
            case "error":
                code: str = (event.error and event.error.code) or "unknown"
                if not self._is_block(code):
                    raise self._failure(code, (event.error and event.error.message) or "no message")
                self._stop_reason = StopReason.REFUSED
            case _:
                pass
        return None

    def read_block(self, body: object) -> bool:
        """
        Read the body of an error response, which may be a filter declining the request.

        Returns
        -------
        bool
            Whether it was, which makes the reply a refusal.
        """
        match body:
            case {"error": {"code": str(code)}} if self._is_block(code):
                self._stop_reason = StopReason.REFUSED
                return True
            case _:
                return False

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
        if self._stop_reason is None:
            raise ServiceError("The reply broke off.")
        is_whole: bool = self._stop_reason in (StopReason.COMPLETED, StopReason.TOOL_CALLS)
        contents: list[Content] = []
        for step in self._steps:
            if step.type == "model_output" and step.text.strip():
                contents.append(Text(step.text))
            elif step.type == "function_call" and is_whole:
                contents.append(ToolCall(step.id, step.name, self._arguments(step)))
        return Reply(
            message=Message(
                Role.ASSISTANT,
                tuple(contents),
                ModelOutput(
                    self._settings.backend,
                    self._settings.model,
                    tuple(self._item(step) for step in self._steps if not step.is_empty),
                )
                if is_whole
                else None,
            ),
            stop_reason=self._stop_reason,
            usage=self._usage,
            model=self._model,
        )

    def _start(self, event: StepStart) -> str | None:
        match event.step:
            case ModelOutputStep(content=content):
                text: str = "".join(part.text for part in content or [] if isinstance(part, TextContent))
                if not self._open_steps and self._steps and self._steps[-1].type == "model_output":
                    # The next interaction goes on in the middle of the text.
                    self._steps[-1].text += text
                    self._open_steps[event.index] = self._steps[-1]
                    return text
                step = GeminiStep("model_output", text=text)
            case ThoughtStep(signature=signature):
                step = GeminiStep("thought", signature=signature or "")
            case FunctionCallStep(id=id, name=name, arguments=arguments):
                step = GeminiStep("function_call", id=id, name=name, arguments=dict(arguments))
            case _:
                return None
        self._steps.append(step)
        self._open_steps[event.index] = step
        return step.text

    def _extend(self, event: StepDelta) -> str | None:
        step: GeminiStep | None = self._open_steps.get(event.index)
        if step is None:
            return None
        match event.delta:
            case TextDelta(text=text):
                step.text += text
                return text
            case ThoughtSignatureDelta(signature=signature):
                step.signature += signature or ""
            case ArgumentsDelta(arguments=arguments):
                step.arguments_json += arguments or ""
            case _:
                pass
        return None

    @staticmethod
    def _arguments(step: GeminiStep) -> dict[str, object]:
        if not step.arguments_json:
            return step.arguments
        try:
            arguments: object = loads(step.arguments_json)
        except JSONDecodeError as error:
            raise ServiceError(f"The arguments of a call of {step.name} are no JSON.") from error
        if not isinstance(arguments, dict):
            raise ServiceError(f"The arguments of a call of {step.name} are no JSON object.")
        return cast("dict[str, object]", arguments)

    @classmethod
    def _item(cls, step: GeminiStep) -> dict[str, object]:
        match step.type:
            case "model_output":
                return {"type": step.type, "content": [{"type": "text", "text": step.text}]}
            case "thought":
                return {"type": step.type, "signature": step.signature}
            case "function_call":
                return {"type": step.type, "id": step.id, "name": step.name, "arguments": cls._arguments(step)}

    @staticmethod
    def _read_status(status: str) -> StopReason:
        match status:
            case "completed":
                return StopReason.COMPLETED
            case "requires_action":
                return StopReason.TOOL_CALLS
            case "incomplete":
                return StopReason.TRUNCATED
            case "failed":
                raise ServiceError("The reply failed without a reason.")
            case _:
                return StopReason.OTHER

    @staticmethod
    def _is_block(code: str) -> bool:
        match code:
            case (
                "safety"
                | "jailbreak"
                | "recitation"
                | "language"
                | "prohibited_content"
                | "spii"
                | "blocklist"
                | "content_blocked"
            ):
                return True
            case _:
                return False

    @staticmethod
    def _failure(code: str, message: str) -> ApiError:
        match code:
            case "rate_limit_exceeded" | "quota_exceeded" | "too_many_requests":
                return RateLimitError(f"{code}: {message}")
            case _:
                return ServiceError(f"{code}: {message}")
