from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Generator, Mapping, Sequence

from .conversation import Message, Request, Tool
from .replies import AsyncReplyStream, Reply, ReplyStream
from .settings import LanguageModelSettings


class LanguageModel(ABC):
    """
    A model of a service, replying to conversations.

    It keeps no conversation: every call sends all messages, so a conversation can move to another model at any turn,
    though not between tool calls and their results. The services are asked not to store it where they offer that
    choice.

    ``reply`` and ``stream`` may be called from several threads. The ``_async`` methods of one object belong to one
    event loop.

    Attributes
    ----------
    settings : LanguageModelSettings
        Backend, model and how it is called.
    """

    def __init__(self, settings: LanguageModelSettings) -> None:
        self.settings: LanguageModelSettings = settings

    def reply(
        self,
        messages: Sequence[Message],
        system_prompt: str | None = None,
        *,
        tools: Sequence[Tool] = (),
        output_schema: Mapping[str, object] | None = None,
    ) -> Reply:
        """
        Reply to a conversation, waiting for the whole reply.

        Parameters
        ----------
        messages : Sequence[Message]
            The conversation from its first message, beginning and ending with one of the user.
        system_prompt : str | None
            Instructions above the conversation, such as the role to take or the language to reply in.
        tools : Sequence[Tool]
            What the model may ask to have run. Pass the same ones again with the results.
        output_schema : Mapping[str, object] | None
            JSON Schema, an object, that the text of the reply follows, such as ``model_json_schema()`` of a Pydantic
            model. Each service enforces some keywords only, so validate what must hold.

        Returns
        -------
        Reply
            The reply. Check its ``stop_reason`` before relying on the text.

        Raises
        ------
        ValueError
            If the conversation is empty, holds an empty message, or does not begin and end with a message of the user.
        ApiError
            If the service gives no reply; the subclass tells why.
        """
        return self.stream(messages, system_prompt, tools=tools, output_schema=output_schema).read_to_end()

    async def reply_async(
        self,
        messages: Sequence[Message],
        system_prompt: str | None = None,
        *,
        tools: Sequence[Tool] = (),
        output_schema: Mapping[str, object] | None = None,
    ) -> Reply:
        """
        Do what ``reply`` does without blocking, e.g. to send several requests at a time.

        Parameters
        ----------
        messages : Sequence[Message]
            As for ``reply``.
        system_prompt : str | None
            As for ``reply``.
        tools : Sequence[Tool]
            As for ``reply``.
        output_schema : Mapping[str, object] | None
            As for ``reply``.

        Returns
        -------
        Reply
            The reply. Check its ``stop_reason`` before relying on the text.

        Raises
        ------
        ValueError
            As for ``reply``.
        ApiError
            As for ``reply``.
        """
        return await self.stream_async(messages, system_prompt, tools=tools, output_schema=output_schema).read_to_end()

    def stream(
        self,
        messages: Sequence[Message],
        system_prompt: str | None = None,
        *,
        tools: Sequence[Tool] = (),
        output_schema: Mapping[str, object] | None = None,
    ) -> ReplyStream:
        """
        Reply to a conversation piece by piece. The request is sent when the first piece is read.

        Parameters
        ----------
        messages : Sequence[Message]
            As for ``reply``.
        system_prompt : str | None
            As for ``reply``.
        tools : Sequence[Tool]
            As for ``reply``.
        output_schema : Mapping[str, object] | None
            As for ``reply``.

        Returns
        -------
        ReplyStream
            The pieces of text, raising an ``ApiError`` while read if the service fails.

        Raises
        ------
        ValueError
            As for ``reply``.
        """
        return ReplyStream(
            self._generate(
                Request(messages=messages, system_prompt=system_prompt, tools=tools, output_schema=output_schema)
            )
        )

    def stream_async(
        self,
        messages: Sequence[Message],
        system_prompt: str | None = None,
        *,
        tools: Sequence[Tool] = (),
        output_schema: Mapping[str, object] | None = None,
    ) -> AsyncReplyStream:
        """
        Do what ``stream`` does without blocking. The call itself is not awaited; its pieces are.

        Parameters
        ----------
        messages : Sequence[Message]
            As for ``reply``.
        system_prompt : str | None
            As for ``reply``.
        tools : Sequence[Tool]
            As for ``reply``.
        output_schema : Mapping[str, object] | None
            As for ``reply``.

        Returns
        -------
        AsyncReplyStream
            The pieces of text, raising an ``ApiError`` while read if the service fails.

        Raises
        ------
        ValueError
            As for ``reply``.
        """
        return AsyncReplyStream(
            self._generate_async(
                Request(messages=messages, system_prompt=system_prompt, tools=tools, output_schema=output_schema)
            )
        )

    @abstractmethod
    def _generate(self, request: Request) -> Generator[str | Reply]:
        """
        Send a request, yield the text of the reply as it arrives and the whole reply last.

        Every error of the SDK is raised as an ``ApiError``.
        """

    @abstractmethod
    def _generate_async(self, request: Request) -> AsyncGenerator[str | Reply]:
        """
        Do what ``_generate`` does without blocking.
        """
