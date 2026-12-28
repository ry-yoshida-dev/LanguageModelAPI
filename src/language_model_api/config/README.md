# config

## Overview

Ready-made YAML presets, one folder per `Backend` value, whose `language_model` section maps onto the fields of
[`LanguageModelSettings`](../settings.py). Model IDs are those the services listed on 2026-12-28; services retire models,
so check them before relying on a preset.

## Components

| Component | Model | Meant for |
| --------- | ----- | --------- |
| [claude/opus_5_6.yaml](./claude/opus_5_6.yaml) | `claude-opus-5-6` | Demanding work |
| [claude/sonnet_5_6.yaml](./claude/sonnet_5_6.yaml) | `claude-sonnet-5-6` | Everyday work at half the price of Opus |
| [claude/haiku_5_5.yaml](./claude/haiku_5_5.yaml) | `claude-haiku-5-5` | Many simple requests |
| [gemini/carbon_4.yaml](./gemini/carbon_4.yaml) | `gemini-4-carbon` | Demanding work |
| [gemini/neon_4.yaml](./gemini/neon_4.yaml) | `gemini-4-neon` | Faster replies than Carbon |
| [gemini/helium.yaml](./gemini/helium.yaml) | `gemini-helium` | Many requests |
| [gpt/astra_6_3.yaml](./gpt/astra_6_3.yaml) | `gpt-6.3-astra` | Demanding work |
| [gpt/sol_6_2.yaml](./gpt/sol_6_2.yaml) | `gpt-6.2-sol` | Everyday work |
| [gpt/luna_6.yaml](./gpt/luna_6.yaml) | `gpt-6-luna` | Many simple requests |
| [grok/grok_4_7.yaml](./grok/grok_4_7.yaml) | `grok-4.7` | The model xAI recommends |
