from enum import StrEnum


class Effort(StrEnum):
    """
    How much a model thinks before it replies; more costs more output tokens and time.

    The levels are those of the services, which do not promise that a level means the same for two models.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"
