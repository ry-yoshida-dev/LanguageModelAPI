# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break the API.

## [Unreleased]

### Added

- `LanguageModelLoader` and `LANGUAGE_MODEL_PRESETS`: Claude, Gemini, GPT and Grok models behind one `LanguageModel`,
  with whole and streamed replies, and the same stop reasons, token counts and errors for every backend.
- `Image` and `Document` contents, tools, replies as JSON of a given schema, and `asyncio` methods, for every backend.
