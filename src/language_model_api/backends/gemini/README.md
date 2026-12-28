# gemini

## Overview

Gemini through the Interactions API of Google.

## Components

| Component | Description |
| --------- | ----------- |
| [language_model.py](./language_model.py) | `GeminiLanguageModel`: sends requests and translates errors. |
| [request_writer.py](./request_writer.py) | `GeminiRequestWriter`: writes a request in the format of the API. |
| [event_reader.py](./event_reader.py) | `InteractionEventReader`: puts the reply together from the events of the stream. |
| [step.py](./step.py) | `GeminiStep`: one step of a reply while it arrives. |
