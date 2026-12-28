from collections.abc import Callable, Iterator

import pytest
from service import Service

from language_model_api import Backend, Effort, LanguageModel, LanguageModelLoader, LanguageModelSettings
from language_model_api.backends.responses_api.grok import GrokLanguageModel

type OpenModel = Callable[[Backend, Effort | None], LanguageModel]

CREDENTIAL_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_ADMIN_KEY",
    "XAI_API_KEY",
)


@pytest.fixture(autouse=True)
def _no_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    for name in CREDENTIAL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    # The Claude SDK looks for a stored login there.
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[Service]:
    with Service() as running:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", running.url)
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", running.url)
        monkeypatch.setenv("OPENAI_BASE_URL", running.url)
        monkeypatch.setattr(GrokLanguageModel, "BASE_URL", running.url)
        yield running


@pytest.fixture
def open_model(service: Service) -> OpenModel:
    def load(backend: Backend, effort: Effort | None = None) -> LanguageModel:
        settings = LanguageModelSettings(
            backend=backend, model="asked-model", max_output_tokens=100, effort=effort, max_retries=0
        )
        return LanguageModelLoader.load(settings, api_key="test-key")

    return load
