import asyncio
from pathlib import Path

import pytest
from conftest import OpenModel
from service import Service
from service_events import reply_events

from language_model_api import (
    Backend,
    Document,
    Image,
    ImageFormat,
    Message,
    RequestError,
    Role,
    Text,
    ToolCall,
    ToolResult,
)
from language_model_api.conversation.model_output import ModelOutput

PNG = b"\x89PNG\r\n\x1a\n"
PDF = b"%PDF-1.7"
PNG_BASE64 = "iVBORw0KGgo="
PDF_BASE64 = "JVBERi0xLjc="
QUESTION = [Message.user(Document(PDF, "plan.pdf"), Image(PNG), "What is it?")]

sync_and_async = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def test_image_and_document_for_claude(service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(Backend.CLAUDE)
    open_model(Backend.CLAUDE, None).reply(QUESTION)
    document = {"type": "base64", "media_type": "application/pdf", "data": PDF_BASE64}
    image = {"type": "base64", "media_type": "image/png", "data": PNG_BASE64}
    assert service.requests[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "document", "source": document, "title": "plan.pdf"},
                {"type": "image", "source": image},
                {"type": "text", "text": "What is it?"},
            ],
        }
    ]


def test_image_and_document_for_gemini(service: Service, open_model: OpenModel) -> None:
    service.events = reply_events(Backend.GEMINI)
    open_model(Backend.GEMINI, None).reply(QUESTION)
    assert service.requests[0]["input"] == [
        {
            "type": "user_input",
            "content": [
                {"type": "document", "mime_type": "application/pdf", "data": PDF_BASE64},
                {"type": "image", "mime_type": "image/png", "data": PNG_BASE64},
                {"type": "text", "text": "What is it?"},
            ],
        }
    ]


@pytest.mark.parametrize(
    ("backend", "file"),
    [
        (Backend.GPT, {"filename": "plan.pdf", "file_data": f"data:application/pdf;base64,{PDF_BASE64}"}),
        (Backend.GROK, {"file_id": "file_1"}),
    ],
)
def test_image_and_document_for_responses_api(
    backend: Backend, file: dict[str, str], service: Service, open_model: OpenModel
) -> None:
    service.events = reply_events(backend)
    open_model(backend, None).reply(QUESTION)
    assert service.requests[0]["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_file", **file},
                {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_BASE64}", "detail": "auto"},
                {"type": "input_text", "text": "What is it?"},
            ],
        }
    ]


@sync_and_async
@pytest.mark.parametrize("is_deletion_failing", [False, True])
def test_documents_stay_at_xai_for_one_reply_only(
    is_deletion_failing: bool, is_async: bool, service: Service, open_model: OpenModel
) -> None:
    service.events = reply_events(Backend.GROK)
    service.is_deletion_failing = is_deletion_failing
    model = open_model(Backend.GROK, None)
    # The same document twice is one upload.
    messages = [*QUESTION, Message.assistant("A plan."), *QUESTION]
    reply = asyncio.run(model.reply_async(messages)) if is_async else model.reply(messages)
    assert reply.text == "Hello world"
    assert len(service.uploads) == 1
    assert PDF in service.uploads[0]
    assert b"expires_after" in service.uploads[0]
    assert service.deleted_paths == ["/files/file_1"]


@sync_and_async
def test_documents_leave_xai_after_a_failure(is_async: bool, service: Service, open_model: OpenModel) -> None:
    service.status_code = 400
    model = open_model(Backend.GROK, None)

    def ask() -> None:
        if is_async:
            asyncio.run(model.reply_async(QUESTION))
        else:
            model.reply(QUESTION)

    with pytest.raises(RequestError):
        ask()
    assert service.deleted_paths == ["/files/file_1"]


@pytest.mark.parametrize(
    ("data", "image_format"),
    [
        (PNG, ImageFormat.PNG),
        (b"\xff\xd8\xff\xe0", ImageFormat.JPEG),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", ImageFormat.WEBP),
        (b"GIF89a", ImageFormat.GIF),
    ],
)
def test_image_format_comes_from_the_data(data: bytes, image_format: ImageFormat, tmp_path: Path) -> None:
    path = tmp_path / "image.bin"
    path.write_bytes(data)
    assert Image.from_path(path).format is image_format


def test_document_is_named_after_its_file(tmp_path: Path) -> None:
    path = tmp_path / "plan.pdf"
    path.write_bytes(PDF)
    assert Document.from_path(path) == Document(PDF, "plan.pdf")


def test_invalid_contents() -> None:
    with pytest.raises(ValueError, match="blank"):
        Text(" \n")
    with pytest.raises(ValueError, match="must be a JPEG"):
        Image(PDF)
    with pytest.raises(ValueError, match="must be a JPEG"):
        # A sound file, in the same container as WebP.
        Image(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    with pytest.raises(ValueError, match="PDF"):
        Document(PNG)
    with pytest.raises(ValueError, match="name"):
        Document(PDF, " ")


def test_bytes_stay_out_of_the_representation() -> None:
    assert repr(Image(PNG)) == "Image()"
    assert repr(Document(PDF, "plan.pdf")) == "Document(name='plan.pdf')"


def test_raw_output_stays_out_of_the_representation() -> None:
    output = ModelOutput(Backend.CLAUDE, "m", ({"type": "thinking", "signature": "abc"},))
    message = Message(Role.ASSISTANT, (Text("Hi"),), output)
    assert repr(message) == repr(Message.assistant("Hi"))
    assert message != Message.assistant("Hi")


def test_contents_of_the_wrong_role() -> None:
    call = ToolCall("call_1", "weather", {})
    with pytest.raises(ValueError, match="user cannot hold a ToolCall"):
        Message.user(call)
    with pytest.raises(ValueError, match="assistant cannot hold a ToolResult"):
        Message(Role.ASSISTANT, (ToolResult(call, "Sunny"),))
