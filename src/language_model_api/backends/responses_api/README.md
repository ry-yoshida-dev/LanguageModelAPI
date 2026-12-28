# responses_api

## Overview

Services that speak the Responses API of OpenAI.

## Components

| Component | Description |
| --------- | ----------- |
| [language_model.py](./language_model.py) | `ResponsesApiLanguageModel`: sends requests and translates errors, whatever the service. |
| [request_writer.py](./request_writer.py) | `ResponsesApiRequestWriter`: writes a request in the format of the API. |
| [event_reader.py](./event_reader.py) | `ResponseEventReader`: reads the events of the stream. |
| [strict_schema.py](./strict_schema.py) | Rewrites a JSON Schema into the form strict output needs. |
| [gpt.py](./gpt.py) | `GptLanguageModel`: OpenAI. |
| [grok.py](./grok.py) | `GrokLanguageModel`: xAI, with documents as uploaded files. |
