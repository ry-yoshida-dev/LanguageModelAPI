"""What a message is made of."""

from .document import Document
from .image import Image
from .image_format import ImageFormat
from .text import Text
from .tool_call import ToolCall
from .tool_result import ToolResult

type Content = Text | Image | Document | ToolCall | ToolResult

__all__ = ["Content", "Document", "Image", "ImageFormat", "Text", "ToolCall", "ToolResult"]
