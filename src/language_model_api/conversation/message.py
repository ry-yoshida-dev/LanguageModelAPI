from dataclasses import dataclass, field
from typing import Self

from .contents import Content, Document, Image, Text, ToolCall, ToolResult
from .model_output import ModelOutput
from .role import Role


@dataclass(frozen=True)
class Message:
    """
    One turn of a conversation; ``user`` and ``assistant`` are the short ways to write one.

    Attributes
    ----------
    role : Role
        Who wrote it.
    contents : tuple[Content, ...]
        What it is made of, in order: text, images, documents and tool results of the user, text and tool calls of the
        assistant. Only a reply that ended before its first word has none.
    model_output : ModelOutput | None
        The same turn as its service wrote it, set in the messages of replies.

    Raises
    ------
    ValueError
        If a content cannot come from the role.
    """

    role: Role
    contents: tuple[Content, ...]
    model_output: ModelOutput | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        allowed: tuple[type, ...] = (Text, Image, Document, ToolResult) if self.role is Role.USER else (Text, ToolCall)
        for content in self.contents:
            if type(content) not in allowed:
                raise ValueError(f"A message of the {self.role} cannot hold a {type(content).__name__}.")

    @classmethod
    def user(cls, *contents: str | Content) -> Self:
        """
        Write a message of the user.

        Parameters
        ----------
        *contents : str | Content
            Its contents in order; a ``str`` is a ``Text``.

        Returns
        -------
        Self
            The message.
        """
        return cls(Role.USER, tuple(Text(content) if isinstance(content, str) else content for content in contents))

    @classmethod
    def assistant(cls, text: str) -> Self:
        """
        Write a message of the assistant, e.g. from a stored conversation. For a reply at hand, use ``reply.message``.

        Parameters
        ----------
        text : str
            What it said.

        Returns
        -------
        Self
            The message.
        """
        return cls(Role.ASSISTANT, (Text(text),))
