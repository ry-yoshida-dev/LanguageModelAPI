from enum import StrEnum


class StopReason(StrEnum):
    """
    Why a reply ended.

    Attributes
    ----------
    COMPLETED : str
        The model said all it wanted to.
    TOOL_CALLS : str
        The model waits for the results of ``Reply.tool_calls``.
    TRUNCATED : str
        ``max_output_tokens`` or the context window ran out; the text breaks off or is empty.
    REFUSED : str
        The model or a filter of the service declined; the text is empty or incomplete.
    OTHER : str
        A reason of the service that is none of the above, e.g. Claude finding no reply that fits the output schema.
    """

    COMPLETED = "completed"
    TOOL_CALLS = "tool_calls"
    TRUNCATED = "truncated"
    REFUSED = "refused"
    OTHER = "other"
