from collections.abc import Mapping
from dataclasses import dataclass

from ..backend import Backend


@dataclass(frozen=True)
class ModelOutput:
    """
    A reply in the format of its service, with the encrypted thinking the model wants back to go on from it.

    Attributes
    ----------
    backend : Backend
        Service that ran the model.
    model : str
        Model ID that was asked for; other models cannot read the thinking.
    items : tuple[Mapping[str, object], ...]
        The parts of the reply as JSON.
    """

    backend: Backend
    model: str
    items: tuple[Mapping[str, object], ...]
