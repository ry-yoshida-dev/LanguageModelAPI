# replies

## Overview

What a model sends back.

## Components

| Component | Description |
| --------- | ----------- |
| [reply.py](./reply.py) | `Reply`: the whole reply, with its text, JSON and tool calls. |
| [reply_stream.py](./reply_stream.py) | `ReplyStream`: its text piece by piece. |
| [async_reply_stream.py](./async_reply_stream.py) | `AsyncReplyStream`: the same for `asyncio`. |
| [stop_reason.py](./stop_reason.py) | `StopReason`: why it ended. |
| [token_usage.py](./token_usage.py) | `TokenUsage`: tokens it took. |
