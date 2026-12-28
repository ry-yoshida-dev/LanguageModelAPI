from base64 import b64encode
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from .image_format import ImageFormat


@dataclass(frozen=True)
class Image:
    """
    Image shown to the model.

    Attributes
    ----------
    data : bytes
        Content of a JPEG, PNG, WebP or GIF file.

    Raises
    ------
    ValueError
        If the data is of no such format.
    """

    data: bytes = field(repr=False)

    def __post_init__(self) -> None:
        _ = self.format

    @classmethod
    def from_path(cls, path: Path) -> Self:
        """
        Read an image file.

        Parameters
        ----------
        path : Path
            The file.

        Returns
        -------
        Self
            The image.
        """
        return cls(path.read_bytes())

    @property
    def format(self) -> ImageFormat:
        """
        Format the data itself states, whatever the name of its file.

        Returns
        -------
        ImageFormat
            The format.
        """
        if self.data.startswith(b"\xff\xd8\xff"):
            return ImageFormat.JPEG
        if self.data.startswith(b"\x89PNG\r\n\x1a\n"):
            return ImageFormat.PNG
        if self.data.startswith(b"RIFF") and self.data[8:12] == b"WEBP":
            return ImageFormat.WEBP
        if self.data.startswith((b"GIF87a", b"GIF89a")):
            return ImageFormat.GIF
        raise ValueError("data must be a JPEG, PNG, WebP or GIF image.")

    @property
    def base64(self) -> str:
        """
        The data as text, as it is sent.

        Returns
        -------
        str
            Base64 of the data.
        """
        return b64encode(self.data).decode("ascii")
