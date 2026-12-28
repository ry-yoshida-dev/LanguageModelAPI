from dataclasses import dataclass, field
from typing import Literal


@dataclass
class GeminiStep:
    """
    One step of an interaction, growing with the events that bring it.

    Attributes
    ----------
    type : Literal["model_output", "thought", "function_call"]
        What the API calls the step.
    text : str
        Text of a model output.
    signature : str
        Encrypted thinking of a thought.
    id : str
        ID of a function call.
    name : str
        Function of a function call.
    arguments : dict[str, object]
        Arguments a function call started with.
    arguments_json : str
        Arguments that arrived later, as JSON; they replace ``arguments``.
    """

    type: Literal["model_output", "thought", "function_call"]
    text: str = ""
    signature: str = ""
    id: str = ""
    name: str = ""
    arguments: dict[str, object] = field(default_factory=dict[str, object])
    arguments_json: str = ""

    @property
    def is_empty(self) -> bool:
        """
        Whether nothing arrived for the step, which the API does not take back.

        Returns
        -------
        bool
            True for a text without letters and a thought without its signature.
        """
        return self.type != "function_call" and not self.text and not self.signature
