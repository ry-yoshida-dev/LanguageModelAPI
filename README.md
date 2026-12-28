# LanguageModelAPI

## Overview

`language_model_api` puts the Claude, Gemini, GPT and Grok APIs behind one interface, so a product changes its model by
changing configuration only. It covers text, images, PDFs, tool calls, JSON replies, streaming and `asyncio`, with the
same stop reasons, token counts and errors for every service.

| Backend | Service | Extra | API key | Efforts | Presets |
| ------- | ------- | ----- | ------- | ------- | ------- |
| `claude` | Claude API (Anthropic) | `claude` | `ANTHROPIC_API_KEY` | `low` to `max` | `opus_5_6`, `sonnet_5_6`, `haiku_5_5` |
| `gemini` | Gemini API (Google) | `gemini` | `GEMINI_API_KEY` | `low` to `xhigh` | `carbon_4`, `neon_4`, `helium` |
| `gpt` | OpenAI API | `gpt` | `OPENAI_API_KEY` | `low` to `max` | `astra_6_3`, `sol_6_2`, `luna_6` |
| `grok` | Grok API (xAI) | `grok` | `XAI_API_KEY` | `low` to `xhigh` | `grok_4_7` |

A single model may accept fewer efforts than its service. Every call is billed by the service.

## Installation

```bash
uv pip install "language-model-api[all] @ git+https://github.com/ry-yoshida-dev/LanguageModelAPI" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
# Only the SDKs in use: "language-model-api[claude] @ ...", "language-model-api[gemini,gpt] @ ...", ...
```

Use `uv`, not `pip`, which can take packages of the same names from PyPI.

## Usage

```python
from language_model_api import LANGUAGE_MODEL_PRESETS, LanguageModelLoader, Message

model = LanguageModelLoader.load(LANGUAGE_MODEL_PRESETS.load("claude/opus_5_6"))

reply = model.reply([Message.user("Name three uses of a drone.")], system_prompt="Answer in one line.")
print(reply.text, reply.stop_reason, reply.usage)
```

### Images and PDFs

```python
from pathlib import Path
from language_model_api import Document, Image

plan = Document.from_path(Path("plan.pdf"))
photo = Image.from_path(Path("site.jpg"))
model.reply([Message.user(plan, photo, "Does the photo match the plan?")])
```

xAI documents no way to put a PDF into a request. For Grok it is therefore uploaded to xAI for every reply and deleted
right after; if the deletion fails, the file expires after an hour. GIF images are not among the formats of Grok.

### Streaming

```python
with model.stream([Message.user("Tell me a story.")]) as stream:
    for piece in stream:
        print(piece, end="", flush=True)
    reply = stream.read_to_end()
```

### Conversations

Models keep no conversation, so any of them can take over at any turn:

```python
question = Message.user("Name a prime number.")
answer = model.reply([question])
other = LanguageModelLoader.load(LANGUAGE_MODEL_PRESETS.load("gpt/sol_6_2"))
other.reply([question, answer.message, Message.user("And the next one?")])
```

### Tools

The model asks for a tool, the program runs it and sends the result:

```python
from language_model_api import Tool, ToolResult

weather = Tool(
    name="weather",
    description="Look up the current weather of a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)
messages = [Message.user("Do I need an umbrella in Kyoto?")]
reply = model.reply(messages, tools=[weather])
while reply.tool_calls:
    results = [ToolResult(call, look_up_weather(call.arguments["city"])) for call in reply.tool_calls]
    messages += [reply.message, Message.user(*results)]
    reply = model.reply(messages, tools=[weather])
print(reply.text)
```

The model writes the arguments, so check them before use. Stay with one model from a call to its result: another one
lacks the thinking behind the call and may refuse to go on.

### JSON

```python
city = {"type": "object", "properties": {"name": {"type": "string"}, "population": {"type": "integer"}}}
model.reply([Message.user("What is the largest city of Japan?")], output_schema=city).json()
```

`model_json_schema()` of a Pydantic model works as well. GPT and Grok get the schema with every property required, since
their strict mode knows no optional ones.

### asyncio

`reply_async` and `stream_async` take the same arguments:

```python
replies = await asyncio.gather(*(model.reply_async([Message.user(text)]) for text in texts))

async with model.stream_async([Message.user("Tell me a story.")]) as stream:
    async for piece in stream:
        print(piece, end="", flush=True)
```

### Settings and errors

Models without a preset, and any other setting, go into a YAML file read with `LANGUAGE_MODEL_PRESETS.load_file(path)`:

```yaml
language_model:
  backend: gemini
  model: gemini-3.8-flash
  effort: low
```

Failures are `AuthenticationError`, `RateLimitError`, `RequestError` or `ServiceError`, all of them `ApiError`. A refusal
or a truncated reply is no error; `reply.stop_reason` tells.
