import openai

from ...errors import AuthenticationError
from .language_model import ResponsesApiLanguageModel


class GptLanguageModel(ResponsesApiLanguageModel):
    """
    GPT of OpenAI.
    """

    def _open_client(self, api_key: str | None) -> openai.OpenAI:
        try:
            return openai.OpenAI(
                api_key=api_key, timeout=self.settings.timeout_seconds, max_retries=self.settings.max_retries
            )
        except openai.OpenAIError as error:
            raise AuthenticationError(str(error)) from error

    def _open_async_client(self, api_key: str | None) -> openai.AsyncOpenAI:
        return openai.AsyncOpenAI(
            api_key=api_key, timeout=self.settings.timeout_seconds, max_retries=self.settings.max_retries
        )
