# claude

## Overview

Claude through the Messages API of Anthropic.

## Components

| Component | Description |
| --------- | ----------- |
| [language_model.py](./language_model.py) | `ClaudeLanguageModel`: sends requests and translates errors. |
| [request_writer.py](./request_writer.py) | `ClaudeRequestWriter`: writes a request in the format of the API. |
| [message_reader.py](./message_reader.py) | `ClaudeMessageReader`: reads the message the SDK put together. |
