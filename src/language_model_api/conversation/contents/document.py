from base64 import b64encode
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Self


@dataclass(frozen=True)
class Document:
    """
    PDF file the model reads, pages with figures included.

    Attributes
    ----------
    data : bytes
        Content of the file.
    name : str
        Name of the file, which some models are told.

    Raises
    ------
    ValueError
        If the data is no PDF, or the name is blank.
    """

    MEDIA_TYPE: ClassVar[str] = "application/pdf"

    data: bytes = field(repr=False)
    name: str = "document.pdf"

    def __post_init__(self) -> None:
        if not self.data.startswith(b"%PDF-"):
            raise ValueError("data must be a PDF file.")
        if not self.name.strip():
            raise ValueError("name must not be blank.")

    @classmethod
    def from_path(cls, path: Path) -> Self:
        """
        Read a PDF file.

        Parameters
        ----------
        path : Path
            The file.

        Returns
        -------
        Self
            The document, named after the file.
        """
        return cls(path.read_bytes(), path.name)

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
