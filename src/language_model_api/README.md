# language_model_api

## Overview

Settings, loading and calling of language models that run as a service, and the YAML presets of their models.

## Components

| Component | Description |
| --------- | ----------- |
| [language_model.py](./language_model.py) | `LanguageModel`: replies to conversations, whole or streamed, blocking or not. |
| [language_model_loader.py](./language_model_loader.py) | `LanguageModelLoader`: opens the model of its settings. |
| [settings.py](./settings.py) | `LanguageModelSettings`: backend, model and how it is called. |
| [presets.py](./presets.py) | `LANGUAGE_MODEL_PRESETS`: reads the packaged presets, and YAML files of the same format. |
| [backend.py](./backend.py) | `Backend`: the services to choose from, with the efforts each supports. |
| [effort.py](./effort.py) | `Effort`: how much a model thinks. |
| [conversation/](./conversation/README.md) | What is sent to a model: messages with their contents, and tools. |
| [replies/](./replies/README.md) | What a model sends back. |
| [errors/](./errors/README.md) | Failures of the services. |
| [backends/](./backends/README.md) | One implementation per service. |
| [config/](./config/README.md) | YAML presets of every backend. |
