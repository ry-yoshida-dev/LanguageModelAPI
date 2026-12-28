from collections.abc import Generator, Iterator
from types import TracebackType
from typing import Self

from .reply import Reply


class ReplyStream(Iterator[str]):
    """
    Pieces of text of a reply as they arrive, and the whole reply once they are read.

    Leaving a ``with`` block, or ``close``, drops the connection of a reply that is not read to its end.
    """

    def __init__(self, pieces: Generator[str | Reply]) -> None:
        # The last piece is the whole reply.
        self._pieces: Generator[str | Reply] = pieces
        self._reply: Reply | None = None

    def __next__(self) -> str:
        piece: str | Reply = next(self._pieces)
        if isinstance(piece, Reply):
            self._reply = piece
            # Lets the generator give its connection back.
            return next(self)
        return piece

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def read_to_end(self) -> Reply:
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
        for _ in self:
            pass
        if self._reply is None:
            raise RuntimeError("The stream ended before the reply did.")
        return self._reply

    def close(self) -> None:
        """
        Drop the connection. Nothing happens if the reply is read to its end.
        """
        self._pieces.close()
