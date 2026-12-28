from enum import StrEnum


class Role(StrEnum):
    """
    Who wrote a message.
    """

    USER = "user"
    ASSISTANT = "assistant"
