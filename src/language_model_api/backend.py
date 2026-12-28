from enum import StrEnum

from .effort import Effort


class Backend(StrEnum):
    """
    Service that runs the model.

    Attributes
    ----------
    CLAUDE : str
        Claude API of Anthropic (Messages API).
    GEMINI : str
        Gemini API of Google (Interactions API).
    GPT : str
        OpenAI API (Responses API).
    GROK : str
        Grok API of xAI (Responses API).
    """

    CLAUDE = "claude"
    GEMINI = "gemini"
    GPT = "gpt"
    GROK = "grok"

    @property
    def supported_efforts(self) -> frozenset[Effort]:
        """
        Efforts the service has a level for; a single model may accept fewer.

        Returns
        -------
        frozenset[Effort]
            Every effort, without ``MAX`` for ``GEMINI`` and ``GROK``.
        """
        match self:
            case Backend.CLAUDE | Backend.GPT:
                return frozenset(Effort)
            case Backend.GEMINI | Backend.GROK:
                return frozenset(Effort) - {Effort.MAX}
