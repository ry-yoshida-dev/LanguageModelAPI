# conversation

## Overview

What is sent to a model.

## Components

| Component | Description |
| --------- | ----------- |
| [message.py](./message.py) | `Message`: one turn of a conversation. |
| [contents/](./contents/README.md) | What a message is made of. |
| [role.py](./role.py) | `Role`: who wrote a message. |
| [tool.py](./tool.py) | `Tool`: something the model may ask to have run. |
| [request.py](./request.py) | `Request`: the conversation, system prompt, tools and output schema of one call, checked. |
| [model_output.py](./model_output.py) | `ModelOutput`: a reply in the format of its service, to be sent back unchanged. |
