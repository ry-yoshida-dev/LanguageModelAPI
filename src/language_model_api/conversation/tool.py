from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Tool:
    """
    Something the model may ask to have run. The caller runs it: a model only sends ``ToolCall`` contents.

    Attributes
    ----------
    name : str
        Name in letters, digits and underscores.
    description : str
        What it does and when to use it, for the model.
    parameters : Mapping[str, object]
        JSON Schema of its arguments, an object.

    Raises
    ------
    ValueError
        If the name is blank or the parameters are no object.
    """

    name: str
    description: str
    parameters: Mapping[str, object]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name of a tool must not be blank.")
        if self.parameters.get("type") != "object":
            raise ValueError('parameters of a tool must be a JSON Schema of type "object".')
