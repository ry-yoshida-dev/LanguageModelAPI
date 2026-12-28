from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:
    """
    Tokens a reply took, counted alike for every backend.

    Attributes
    ----------
    input_tokens : int
        Tokens of the system prompt and the conversation, those read from a cache included.
    output_tokens : int
        Tokens the model wrote, its thinking included.
    """

    input_tokens: int
    output_tokens: int
