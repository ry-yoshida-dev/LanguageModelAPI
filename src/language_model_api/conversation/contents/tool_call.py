from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolCall:
    """
    Wish of the model to have a tool run. It is answered with a ``ToolResult``.

    Attributes
    ----------
    id : str
        What tells the calls of a conversation apart.
    name : str
        Name of the tool.
    arguments : Mapping[str, object]
        What to run it with. The model wrote them: check them before use.
    """

    id: str
    name: str
    arguments: Mapping[str, object]
