from dataclasses import dataclass
from json import loads

from ..conversation import Message, Text, ToolCall
from .stop_reason import StopReason
from .token_usage import TokenUsage


@dataclass(frozen=True, kw_only=True)
class Reply:
    """
    Whole reply of a model.

    Attributes
    ----------
    message : Message
        The reply as a turn of the conversation, to be sent back with the next request.
    stop_reason : StopReason
        Why it ended; only ``COMPLETED`` promises the whole text, and JSON that follows an output schema.
    usage : TokenUsage | None
        Tokens it took; None when the service refused without counting them.
    model : str
        Model ID the service reports, which may be more specific than the one asked for.
    """

    message: Message
    stop_reason: StopReason
    usage: TokenUsage | None
    model: str

    @property
    def text(self) -> str:
        """
        What the model said, without its thinking.

        Returns
        -------
        str
            The text.
        """
        return "".join(content.text for content in self.message.contents if isinstance(content, Text))

    def json(self) -> object:
        """
        Read the reply to a request with an output schema.

        Returns
        -------
        object
            The value the model wrote. What the schema demands beyond its shape may not hold: validate it.

        Raises
        ------
        ValueError
            If the reply did not end as ``COMPLETED``, or is no JSON.
        """
        texts: list[str] = [content.text for content in self.message.contents if isinstance(content, Text)]
        if self.stop_reason is not StopReason.COMPLETED or not texts:
            raise ValueError(f"The reply holds no whole JSON: it ended as {self.stop_reason}.")
        # A model may comment on its work before it writes the JSON.
        return loads(texts[-1])

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        """
        Calls the model waits for; all of them are answered together in the next message.

        Returns
        -------
        tuple[ToolCall, ...]
            The calls; none unless ``stop_reason`` is ``TOOL_CALLS``.
        """
        return tuple(content for content in self.message.contents if isinstance(content, ToolCall))
