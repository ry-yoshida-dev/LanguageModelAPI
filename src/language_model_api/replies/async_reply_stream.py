from collections.abc import AsyncGenerator, AsyncIterator
from types import TracebackType
from typing import Self

from .reply import Reply


class AsyncReplyStream(AsyncIterator[str]):
    """
    ``ReplyStream`` of an ``asyncio`` program.
    """

    def __init__(self, pieces: AsyncGenerator[str | Reply]) -> None:
        # The last piece is the whole reply.
        self._pieces: AsyncGenerator[str | Reply] = pieces
        self._reply: Reply | None = None

    async def __anext__(self) -> str:
        piece: str | Reply = await anext(self._pieces)
        if isinstance(piece, Reply):
            self._reply = piece
            # Lets the generator give its connection back.
            return await anext(self)
        return piece

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def read_to_end(self) -> Reply:
        """
        Read the pieces that are left.

        Returns
        -------
        Reply
            The whole reply, pieces read before included.

        Raises
        ------
        ApiError
            If the service fails.
        RuntimeError
            If the stream was closed, or failed, before its end.
        """
        async for _ in self:
            pass
        if self._reply is None:
            raise RuntimeError("The stream ended before the reply did.")
        return self._reply

    async def close(self) -> None:
        """
        Drop the connection. Nothing happens if the reply is read to its end.
        """
        await self._pieces.aclose()
