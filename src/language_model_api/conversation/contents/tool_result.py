from dataclasses import dataclass

from .tool_call import ToolCall


@dataclass(frozen=True)
class ToolResult:
    """
    What a tool gave for a call. Images and documents go into the same message, next to the result.

    Attributes
    ----------
    call : ToolCall
        The call it answers.
    text : str
        Output of the tool, e.g. as JSON, or what went wrong.
    is_error : bool
        Whether the tool failed.
    """

    call: ToolCall
    text: str
    is_error: bool = False
