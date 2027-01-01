# tests

## Overview

Unit tests that need no API key and cost nothing: the real SDKs talk to a local server that plays the streams and errors
of the services.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | Points every SDK at the local server and hides the credentials of the machine. |
| [service.py](./service.py) | `Service`: the local server. |
| [service_events.py](./service_events.py) | The same reply, and the same tool call, as each service streams it. |
| [test_language_model.py](./test_language_model.py) | Requests, replies, streams, stop reasons and errors of every backend. |
| [test_stream_events.py](./test_stream_events.py) | Blocks, failures, token counts and steps that only one service sends. |
| [test_connection.py](./test_connection.py) | Timeouts, retries and services out of reach. |
| [test_contents.py](./test_contents.py) | Images and documents, and the files uploaded for Grok. |
| [test_tools.py](./test_tools.py) | Tool calls, their results and the thinking sent back with them. |
| [test_output_schema.py](./test_output_schema.py) | JSON replies and the schemas sent for them. |
| [test_configuration.py](./test_configuration.py) | Presets, settings, credentials and imports. |
