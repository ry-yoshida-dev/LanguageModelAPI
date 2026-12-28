import os
import subprocess
import sys

import pytest
from service import Service
from service_events import reply_events

from language_model_api import (
    LANGUAGE_MODEL_PRESETS,
    AuthenticationError,
    Backend,
    Effort,
    LanguageModelLoader,
    LanguageModelSettings,
    Message,
)


@pytest.mark.parametrize("name", LANGUAGE_MODEL_PRESETS.names())
def test_presets_lie_in_the_folder_of_their_backend(name: str) -> None:
    settings = LANGUAGE_MODEL_PRESETS.load(name)
    assert name.startswith(f"{settings.backend}/")
    assert settings == LanguageModelSettings(backend=settings.backend, model=settings.model)


def test_every_backend_has_a_preset() -> None:
    assert {name.split("/")[0] for name in LANGUAGE_MODEL_PRESETS.names()} == set(Backend)


def test_invalid_settings() -> None:
    with pytest.raises(ValueError, match="model"):
        LanguageModelSettings(backend=Backend.GPT, model=" ")
    with pytest.raises(ValueError, match="max_output_tokens"):
        LanguageModelSettings(backend=Backend.GPT, model="m", max_output_tokens=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        LanguageModelSettings(backend=Backend.GPT, model="m", timeout_seconds=0.0)
    with pytest.raises(ValueError, match="max_retries"):
        LanguageModelSettings(backend=Backend.GPT, model="m", max_retries=-1)


@pytest.mark.parametrize("backend", [Backend.GEMINI, Backend.GROK])
def test_effort_a_backend_lacks(backend: Backend) -> None:
    with pytest.raises(ValueError, match=r"no effort max.*xhigh"):
        LanguageModelSettings(backend=backend, model="m", effort=Effort.MAX)


@pytest.mark.parametrize("backend", list(Backend))
def test_missing_credentials(backend: Backend) -> None:
    with pytest.raises(AuthenticationError):
        LanguageModelLoader.load(LanguageModelSettings(backend=backend, model="m"))


def test_missing_login_of_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_PROFILE", "missing")
    with pytest.raises(AuthenticationError, match="missing"):
        LanguageModelLoader.load(LanguageModelSettings(backend=Backend.CLAUDE, model="m"))


def test_nothing_of_openai_is_sent_to_xai(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = LanguageModelSettings(backend=Backend.GROK, model="m", max_retries=0)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_ORG_ID", "openai-organization")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "openai-project")
    with pytest.raises(AuthenticationError, match="XAI_API_KEY"):
        LanguageModelLoader.load(settings)
    monkeypatch.setenv("XAI_API_KEY", "xai-key")
    service.events = reply_events(Backend.GROK)
    LanguageModelLoader.load(settings).reply([Message.user("Hi")])
    assert service.headers[0]["authorization"] == "Bearer xai-key"
    assert not [value for value in service.headers[0].values() if value.startswith("openai-")]


def test_import_loads_no_sdk() -> None:
    code = "import sys, language_model_api; print({'anthropic', 'openai', 'google.genai'} & set(sys.modules))"
    environment = {**os.environ, "PYTHONPATH": "src"}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=environment)
    assert result.stdout.strip() == "set()"
