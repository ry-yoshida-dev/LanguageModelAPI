from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .message import Message
from .role import Role
from .tool import Tool


@dataclass(frozen=True, kw_only=True)
class Request:
    """
    Everything a reply depends on besides the settings of the model.

    Attributes
    ----------
    messages : Sequence[Message]
        The conversation from its first message, beginning and ending with one of the user.
    system_prompt : str | None
        Instructions above the conversation.
    tools : Sequence[Tool]
        What the model may ask to have run.
    output_schema : Mapping[str, object] | None
        JSON Schema the text of the reply follows; None leaves the text free.

    Raises
    ------
    ValueError
        If the conversation is empty, holds an empty message, or does not begin and end with a message of the user.
    """

    messages: Sequence[Message]
    system_prompt: str | None = None
    tools: Sequence[Tool] = ()
    output_schema: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("messages must not be empty.")
        if self.messages[0].role is not Role.USER or self.messages[-1].role is not Role.USER:
            raise ValueError("messages must begin and end with a message of the user.")
        if not all(message.contents for message in self.messages):
            raise ValueError("messages must not hold a message without contents.")
