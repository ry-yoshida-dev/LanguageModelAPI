from dataclasses import dataclass


@dataclass(frozen=True)
class Text:
    """
    Text of a message.

    Attributes
    ----------
    text : str
        What it says.

    Raises
    ------
    ValueError
        If the text is blank, which the services refuse.
    """

    text: str

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("text must not be blank.")
