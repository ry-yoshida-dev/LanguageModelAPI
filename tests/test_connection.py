"""Timeouts, retries and services that cannot be reached."""

import asyncio
from time import perf_counter

import pytest
from service import Service

from language_model_api import Backend, LanguageModel, LanguageModelLoader, LanguageModelSettings, Message, ServiceError

QUESTION = [Message.user("Hi")]

every_backend = pytest.mark.parametrize("backend", list(Backend))
sync_and_async = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def load(backend: Backend, *, max_retries: int = 0, timeout_seconds: float = 600.0) -> LanguageModel:
    settings = LanguageModelSettings(
        backend=backend, model="m", max_retries=max_retries, timeout_seconds=timeout_seconds
    )
    return LanguageModelLoader.load(settings, api_key="test-key")


def ask(model: LanguageModel, is_async: bool) -> None:
    if is_async:
        asyncio.run(model.reply_async(QUESTION))
    else:
        model.reply(QUESTION)


@every_backend
@sync_and_async
def test_silence_ends_after_the_timeout(backend: Backend, is_async: bool, service: Service) -> None:
    service.delay_seconds = 1.5
    start = perf_counter()
    with pytest.raises(ServiceError):
        ask(load(backend, timeout_seconds=0.1), is_async)
    assert perf_counter() - start < 1.0


@every_backend
@sync_and_async
def test_service_out_of_reach(backend: Backend, is_async: bool, service: Service) -> None:
    service.close()
    with pytest.raises(ServiceError):
        ask(load(backend), is_async)


@every_backend
@pytest.mark.parametrize("max_retries", [0, 1])
def test_retries_follow_the_first_attempt(backend: Backend, max_retries: int, service: Service) -> None:
    service.status_code = 503
    service.error = {"error": {"code": "overloaded", "message": "Some message."}}
    with pytest.raises(ServiceError):
        load(backend, max_retries=max_retries).reply(QUESTION)
    assert len(service.requests) == max_retries + 1
