from abc import abstractmethod
from collections.abc import AsyncGenerator, Generator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, AbstractContextManager, nullcontext
from functools import cached_property

import openai
from openai.types.responses import ResponseInputFileParam

from ...conversation import Document, Request
from ...errors import ApiError, ServiceError
from ...errors.status_code import error_for_status_code
from ...language_model import LanguageModel
from ...replies import Reply
from ...settings import LanguageModelSettings
from .event_reader import ResponseEventReader
from .request_writer import ResponsesApiRequestWriter


class ResponsesApiLanguageModel(LanguageModel):
    """
    Model of a service that speaks the Responses API of OpenAI.
    """

    def __init__(self, settings: LanguageModelSettings, api_key: str | None = None) -> None:
        super().__init__(settings)
        self._api_key: str | None = api_key
        self._writer: ResponsesApiRequestWriter = ResponsesApiRequestWriter(settings)
        self._client: openai.OpenAI = self._open_client(api_key)

    @cached_property
    def _async_client(self) -> openai.AsyncOpenAI:
        return self._open_async_client(self._api_key)

    @abstractmethod
    def _open_client(self, api_key: str | None) -> openai.OpenAI:
        """
        Open the client of the service, raising an ``AuthenticationError`` without credentials.
        """

    @abstractmethod
    def _open_async_client(self, api_key: str | None) -> openai.AsyncOpenAI:
        """
        Do what ``_open_client`` does for ``asyncio``.
        """

    def _attach(
        self, documents: Sequence[Document]
    ) -> AbstractContextManager[Mapping[Document, ResponseInputFileParam]]:
        """
        Make documents available to the service while a request runs, by default inside the request itself.
        """
        return nullcontext({document: self._writer.inline_file(document) for document in documents})

    def _attach_async(
        self, documents: Sequence[Document]
    ) -> AbstractAsyncContextManager[Mapping[Document, ResponseInputFileParam]]:
        """
        Do what ``_attach`` does without blocking.
        """
        return nullcontext({document: self._writer.inline_file(document) for document in documents})

    def _generate(self, request: Request) -> Generator[str | Reply]:
        reader: ResponseEventReader = ResponseEventReader(self.settings)
        try:
            with (
                self._attach(self._writer.documents(request)) as files,
                self._client.responses.create(
                    model=self.settings.model,
                    max_output_tokens=self.settings.max_output_tokens,
                    instructions=self._writer.instructions(request),
                    input=self._writer.input(request, files),
                    tools=self._writer.tools(request),
                    text=self._writer.text(request),
                    reasoning=self._writer.reasoning(),
                    include=["reasoning.encrypted_content"],
                    # Kept by the service otherwise, for features that are not used here.
                    store=False,
                    stream=True,
                ) as events,
            ):
                for event in events:
                    if piece := reader.read(event):
                        yield piece
                yield reader.reply()
        except openai.OpenAIError as error:
            raise self._api_error(error) from error

    async def _generate_async(self, request: Request) -> AsyncGenerator[str | Reply]:
        reader: ResponseEventReader = ResponseEventReader(self.settings)
        try:
            async with (
                self._attach_async(self._writer.documents(request)) as files,
                await self._async_client.responses.create(
                    model=self.settings.model,
                    max_output_tokens=self.settings.max_output_tokens,
                    instructions=self._writer.instructions(request),
                    input=self._writer.input(request, files),
                    tools=self._writer.tools(request),
                    text=self._writer.text(request),
                    reasoning=self._writer.reasoning(),
                    include=["reasoning.encrypted_content"],
                    store=False,
                    stream=True,
                ) as events,
            ):
                async for event in events:
                    if piece := reader.read(event):
                        yield piece
                yield reader.reply()
        except openai.OpenAIError as error:
            raise self._api_error(error) from error

    def _api_error(self, error: openai.OpenAIError) -> ApiError:
        if isinstance(error, openai.APIStatusError):
            return error_for_status_code(error.status_code, str(error))
        return ServiceError(str(error))
