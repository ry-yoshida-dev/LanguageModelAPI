from .backend import Backend
from .language_model import LanguageModel
from .settings import LanguageModelSettings


class LanguageModelLoader:
    """
    Opens the model of its settings, importing the SDK of its backend only.
    """

    @staticmethod
    def load(settings: LanguageModelSettings, api_key: str | None = None) -> LanguageModel:
        """
        Open a model. Nothing is sent to the service yet.

        Parameters
        ----------
        settings : LanguageModelSettings
            Backend, model and how it is called.
        api_key : str | None
            Key of the service, e.g. from a secret manager; None takes the credentials the SDK finds, first of all
            ``ANTHROPIC_API_KEY``, ``GEMINI_API_KEY``, ``OPENAI_API_KEY`` or ``XAI_API_KEY``.

        Returns
        -------
        LanguageModel
            The model.

        Raises
        ------
        AuthenticationError
            If there are no credentials. Wrong ones are only noticed by the first reply.
        ModuleNotFoundError
            If the SDK of the backend, an extra of this package, is not installed.
        """
        match settings.backend:
            case Backend.CLAUDE:
                from .backends.claude.language_model import ClaudeLanguageModel

                return ClaudeLanguageModel(settings, api_key)
            case Backend.GEMINI:
                from .backends.gemini.language_model import GeminiLanguageModel

                return GeminiLanguageModel(settings, api_key)
            case Backend.GPT:
                from .backends.responses_api.gpt import GptLanguageModel

                return GptLanguageModel(settings, api_key)
            case Backend.GROK:
                from .backends.responses_api.grok import GrokLanguageModel

                return GrokLanguageModel(settings, api_key)
