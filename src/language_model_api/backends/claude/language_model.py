from collections.abc import AsyncGenerator, Generator
from functools import cached_property

import anthropic
from anthropic.types import OutputConfigParam

from ...conversation import Request
from ...errors import ApiError, AuthenticationError, ServiceError
from ...errors.status_code import error_for_status_code
from ...language_model import LanguageModel
from ...replies import Reply
from ...settings import LanguageModelSettings
from .message_reader import ClaudeMessageReader
from .request_writer import ClaudeRequestWriter


class ClaudeLanguageModel(LanguageModel):
    """
    Claude through the Messages API of Anthropic.
    """

    def __init__(self, settings: LanguageModelSettings, api_key: str | None = None) -> None:
        super().__init__(settings)
        self._api_key: str | None = api_key
        self._writer: ClaudeRequestWriter = ClaudeRequestWriter(settings)
        self._reader: ClaudeMessageReader = ClaudeMessageReader(settings)
        try:
            self._client: anthropic.Anthropic = anthropic.Anthropic(
                api_key=api_key, timeout=settings.timeout_seconds, max_retries=settings.max_retries
            )
        except anthropic.CredentialsError as error:
            raise AuthenticationError(str(error)) from error
        # The SDK would notice only when a request is sent, with a TypeError.
        if self._client.api_key is None and self._client.auth_token is None and self._client.credentials is None:
            raise AuthenticationError("No credentials of the Claude API. Set ANTHROPIC_API_KEY or pass api_key.")

    @cached_property
    def _async_client(self) -> anthropic.AsyncAnthropic:
        return anthropic.AsyncAnthropic(
            api_key=self._api_key, timeout=self.settings.timeout_seconds, max_retries=self.settings.max_retries
        )

    def _generate(self, request: Request) -> Generator[str | Reply]:
        output_config: OutputConfigParam | anthropic.Omit = self._writer.output_config(request)
        try:
            with self._client.messages.stream(
                model=self.settings.model,
                max_tokens=self.settings.max_output_tokens,
                system=self._writer.system(request),
                messages=self._writer.messages(request),
                tools=self._writer.tools(request),
                output_config=output_config,
            ) as stream:
                yield from stream.text_stream
                yield self._reader.read(stream.get_final_message())
        except anthropic.AnthropicError as error:
            raise self._api_error(error) from error
        except ValueError as error:
            # How the SDK reports arguments of a tool call that are no JSON.
            raise ServiceError(str(error)) from error

    async def _generate_async(self, request: Request) -> AsyncGenerator[str | Reply]:
        output_config: OutputConfigParam | anthropic.Omit = self._writer.output_config(request)
        try:
            async with self._async_client.messages.stream(
                model=self.settings.model,
                max_tokens=self.settings.max_output_tokens,
                system=self._writer.system(request),
                messages=self._writer.messages(request),
                tools=self._writer.tools(request),
                output_config=output_config,
            ) as stream:
                async for piece in stream.text_stream:
                    yield piece
                yield self._reader.read(await stream.get_final_message())
        except anthropic.AnthropicError as error:
            raise self._api_error(error) from error
        except ValueError as error:
            # How the SDK reports arguments of a tool call that are no JSON.
            raise ServiceError(str(error)) from error

    @staticmethod
    def _api_error(error: anthropic.AnthropicError) -> ApiError:
        match error:
            case anthropic.APIStatusError():
                return error_for_status_code(error.status_code, str(error))
            case anthropic.CredentialsError():
                return AuthenticationError(str(error))
            case _:
                return ServiceError(str(error))
