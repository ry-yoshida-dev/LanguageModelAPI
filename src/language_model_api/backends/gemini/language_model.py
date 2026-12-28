from collections.abc import AsyncGenerator, Generator
from functools import cached_property
from http import HTTPStatus
from typing import cast

from google import genai

# The SDK exports the errors and streams of its Interactions API nowhere else.
from google.genai._interactions import APIStatusError, AsyncStream, GeminiNextGenAPIClientError, Stream
from google.genai.errors import ContinuationInterruptedError
from google.genai.interactions import InteractionSSEEvent
from google.genai.types import HttpOptions, HttpRetryOptions

from ...conversation import Request
from ...errors import ApiError, AuthenticationError, ServiceError
from ...errors.status_code import error_for_status_code
from ...language_model import LanguageModel
from ...replies import Reply
from ...settings import LanguageModelSettings
from .event_reader import InteractionEventReader
from .request_writer import GeminiRequestWriter


class GeminiLanguageModel(LanguageModel):
    """
    Gemini through the Interactions API of Google.
    """

    def __init__(self, settings: LanguageModelSettings, api_key: str | None = None) -> None:
        super().__init__(settings)
        self._api_key: str | None = api_key
        self._writer: GeminiRequestWriter = GeminiRequestWriter(settings)
        self._client: genai.Client = self._open_client()

    @cached_property
    def _async_client(self) -> genai.Client:
        return self._open_client()

    def _open_client(self) -> genai.Client:
        options: HttpOptions = HttpOptions(
            timeout=round(self.settings.timeout_seconds * 1000),
            retry_options=HttpRetryOptions(attempts=self.settings.max_retries + 1),
        )
        try:
            return genai.Client(api_key=self._api_key, http_options=options)
        except ValueError as error:
            raise AuthenticationError(str(error)) from error

    def _generate(self, request: Request) -> Generator[str | Reply]:
        reader: InteractionEventReader = InteractionEventReader(self.settings)
        try:
            with cast(
                "Stream[InteractionSSEEvent]",
                self._client.interactions.create(request={"body": self._writer.write(request)}),
            ) as events:
                for event in events:
                    if piece := reader.read(event):
                        yield piece
        except APIStatusError as error:
            if not reader.read_block(error.body):
                raise self._api_error(error) from error
        except (GeminiNextGenAPIClientError, ContinuationInterruptedError) as error:
            raise ServiceError(str(error)) from error
        yield reader.reply()

    async def _generate_async(self, request: Request) -> AsyncGenerator[str | Reply]:
        reader: InteractionEventReader = InteractionEventReader(self.settings)
        try:
            async with cast(
                "AsyncStream[InteractionSSEEvent]",
                await self._async_client.aio.interactions.create(request={"body": self._writer.write(request)}),
            ) as events:
                async for event in events:
                    if piece := reader.read(event):
                        yield piece
        except APIStatusError as error:
            if not reader.read_block(error.body):
                raise self._api_error(error) from error
        except (GeminiNextGenAPIClientError, ContinuationInterruptedError) as error:
            raise ServiceError(str(error)) from error
        yield reader.reply()

    @staticmethod
    def _api_error(error: APIStatusError) -> ApiError:
        # A wrong key is a 400 here, unlike in the other services.
        if "API_KEY_INVALID" in str(error.body):
            return AuthenticationError(str(error))
        return error_for_status_code(error.status_code or HTTPStatus.INTERNAL_SERVER_ERROR, str(error))
