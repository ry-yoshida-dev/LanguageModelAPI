import os
from collections.abc import AsyncGenerator, Generator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from typing import ClassVar

import openai
from openai.types import file_create_params
from openai.types.responses import ResponseInputFileParam

from ...conversation import Document
from ...errors import ApiError, AuthenticationError
from .language_model import ResponsesApiLanguageModel


class GrokLanguageModel(ResponsesApiLanguageModel):
    """
    Grok of xAI, whose documentation calls it with the SDK of OpenAI.

    It takes documents only as uploaded files. They are deleted once the reply ends, and expire on their own after an
    hour should that fail.
    """

    BASE_URL: ClassVar[str] = "https://api.grok.com/v1"
    API_KEY_VARIABLE: ClassVar[str] = "XAI_API_KEY"
    FILE_LIFETIME: ClassVar[file_create_params.ExpiresAfter] = {"anchor": "created_at", "seconds": 3600}

    def _open_client(self, api_key: str | None) -> openai.OpenAI:
        client: openai.OpenAI = openai.OpenAI(
            api_key=self._key(api_key),
            base_url=self.BASE_URL,
            timeout=self.settings.timeout_seconds,
            max_retries=self.settings.max_retries,
        )
        # Read from the environment by the SDK, and of no concern to xAI.
        client.organization = None
        client.project = None
        return client

    def _open_async_client(self, api_key: str | None) -> openai.AsyncOpenAI:
        client: openai.AsyncOpenAI = openai.AsyncOpenAI(
            api_key=self._key(api_key),
            base_url=self.BASE_URL,
            timeout=self.settings.timeout_seconds,
            max_retries=self.settings.max_retries,
        )
        client.organization = None
        client.project = None
        return client

    def _key(self, api_key: str | None) -> str:
        # Without a key, the SDK would send the one of OpenAI to xAI.
        key: str | None = api_key or os.environ.get(self.API_KEY_VARIABLE)
        if not key:
            raise AuthenticationError(f"No credentials of the Grok API. Set {self.API_KEY_VARIABLE} or pass api_key.")
        return key

    @contextmanager
    def _attach(self, documents: Sequence[Document]) -> Generator[Mapping[Document, ResponseInputFileParam]]:
        files: dict[Document, ResponseInputFileParam] = {}
        file_ids: list[str] = []
        try:
            for document in documents:
                file = self._client.files.create(
                    file=(document.name, document.data, document.MEDIA_TYPE),
                    purpose="assistants",
                    expires_after=self.FILE_LIFETIME,
                )
                file_ids.append(file.id)
                files[document] = {"type": "input_file", "file_id": file.id}
            yield files
        finally:
            for file_id in file_ids:
                try:
                    self._client.files.delete(file_id)
                except openai.OpenAIError:
                    # The reply is worth more than the deletion, and the file expires.
                    continue

    @asynccontextmanager
    async def _attach_async(
        self, documents: Sequence[Document]
    ) -> AsyncGenerator[Mapping[Document, ResponseInputFileParam]]:
        files: dict[Document, ResponseInputFileParam] = {}
        file_ids: list[str] = []
        try:
            for document in documents:
                file = await self._async_client.files.create(
                    file=(document.name, document.data, document.MEDIA_TYPE),
                    purpose="assistants",
                    expires_after=self.FILE_LIFETIME,
                )
                file_ids.append(file.id)
                files[document] = {"type": "input_file", "file_id": file.id}
            yield files
        finally:
            for file_id in file_ids:
                try:
                    await self._async_client.files.delete(file_id)
                except openai.OpenAIError:
                    continue

    def _api_error(self, error: openai.OpenAIError) -> ApiError:
        # A wrong key is a 400 without a code of its own here, unlike at OpenAI.
        if isinstance(error, openai.APIStatusError) and "Incorrect API key" in str(error.body):
            return AuthenticationError(f"{error} {error.body}")
        return super()._api_error(error)
