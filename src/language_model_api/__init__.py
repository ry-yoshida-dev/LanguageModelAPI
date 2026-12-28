"""
Claude, Gemini, GPT and Grok models behind one interface, switched by configuration.
"""

from .backend import Backend
from .conversation import Content, Document, Image, ImageFormat, Message, Role, Text, Tool, ToolCall, ToolResult
from .effort import Effort
from .errors import ApiError, AuthenticationError, RateLimitError, RequestError, ServiceError
from .language_model import LanguageModel
from .language_model_loader import LanguageModelLoader
from .presets import LANGUAGE_MODEL_PRESETS
from .replies import AsyncReplyStream, Reply, ReplyStream, StopReason, TokenUsage
from .settings import LanguageModelSettings

__all__ = [
    "LANGUAGE_MODEL_PRESETS",
    "ApiError",
    "AsyncReplyStream",
    "AuthenticationError",
    "Backend",
    "Content",
    "Document",
    "Effort",
    "Image",
    "ImageFormat",
    "LanguageModel",
    "LanguageModelLoader",
    "LanguageModelSettings",
    "Message",
    "RateLimitError",
    "Reply",
    "ReplyStream",
    "RequestError",
    "Role",
    "ServiceError",
    "StopReason",
    "Text",
    "TokenUsage",
    "Tool",
    "ToolCall",
    "ToolResult",
]
