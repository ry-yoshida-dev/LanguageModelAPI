from dataclasses import dataclass

from .backend import Backend
from .effort import Effort


@dataclass(frozen=True, kw_only=True)
class LanguageModelSettings:
    """
    Which model replies and how it is called: the ``language_model`` section of a configuration.

    API keys are not settings, so that a configuration can be committed; see ``LanguageModelLoader.load``.

    Attributes
    ----------
    backend : Backend
        Service that runs the model, written by value.
    model : str
        Model ID of the service, such as ``"claude-opus-5-6"``.
    max_output_tokens : int
        Most tokens a reply may take, thinking included except for ``GROK``. A reply that reaches it is
        ``StopReason.TRUNCATED``, possibly before its first word.
    effort : Effort | None
        How much the model thinks; None leaves it to the default of the model.
    timeout_seconds : float
        Longest wait for the service to respond.
    max_retries : int
        Times a request is sent again after a rate limit, a failure of the service or a lost connection. A reply that
        breaks off after it started is not requested again.

    Raises
    ------
    ValueError
        If the model is blank, a number is out of range, or the backend has no such effort.
    """

    backend: Backend
    model: str
    max_output_tokens: int = 32000
    effort: Effort | None = None
    timeout_seconds: float = 600.0
    max_retries: int = 2

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model must not be blank.")
        if self.max_output_tokens < 1:
            raise ValueError(f"max_output_tokens must be at least 1, got {self.max_output_tokens}.")
        if self.timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {self.timeout_seconds}.")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must not be negative, got {self.max_retries}.")
        if self.effort is not None and self.effort not in self.backend.supported_efforts:
            raise ValueError(
                f"{self.backend} has no effort {self.effort}. "
                + f"supported: {[effort.value for effort in Effort if effort in self.backend.supported_efforts]}"
            )
