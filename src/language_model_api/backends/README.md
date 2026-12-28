# backends

## Overview

One implementation of [`LanguageModel`](../language_model.py) per service, on the SDK of that service.

## Components

| Component | Description |
| --------- | ----------- |
| [claude/](./claude/README.md) | Messages API of Anthropic. |
| [gemini/](./gemini/README.md) | Interactions API of Google. |
| [responses_api/](./responses_api/README.md) | GPT and Grok, which share the Responses API of OpenAI. |
