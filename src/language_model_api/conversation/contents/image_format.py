from enum import StrEnum


class ImageFormat(StrEnum):
    """
    Media type of an image. Grok does not list GIF among the formats it reads.
    """

    JPEG = "image/jpeg"
    PNG = "image/png"
    WEBP = "image/webp"
    GIF = "image/gif"
