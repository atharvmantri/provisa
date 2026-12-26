"""REQ-2404, REQ-1914: what the compiled adapter leaves to Python of the reads it answers (their
access log lines, spans and metrics) waits while this process builds a model.

Measured on a 4-core runner with six connections reading as fast as they could: written as they
came, the log lines of kept reads held the interpreter about 0.6 of the time, and a row rule's save
waited 15 to 22 s beside kept reads against 8 to 10 s beside Python's. The build held no lock
longer (its turn came at once); it lost the interpreter after each read of the control plane."""

# Requirements: REQ-2404, REQ-1914

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from typing import Any

import pytest

from provisa.api import app as app_module
from provisa.api import http_graphql, model_reload, otel_setup


class _Adapter:
    """What the adapter has for Python, as the compiled one hands it over."""

    def __init__(self) -> None:
        self.log: list[tuple[str, int, str, int]] = []
        self.traces: list[tuple[Any, ...]] = []

    def answered(self, n: int, start: int = 0) -> None:
        for i in range(start, start + n):
            self.log.append(("127.0.0.1", 40000 + i, "/data/cypher", 200))
            self.traces.append(("template", i))

    def take_passes(self) -> list[tuple[str, int]]:
        return []

    def take_egress(self) -> dict[str, int]:
        return {}

    def take_answered(self) -> list[tuple[str, str]]:
        return []

    def take_log(self) -> list[tuple[str, int, str, int]]:
        taken, self.log = self.log, []
        return taken

    def take_cut(self) -> list[tuple[str, str]]:
        return []

    def take_traces(self) -> list[tuple[Any, ...]]:
        taken, self.traces = self.traces, []
        return taken


class _Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.ports: list[int] = []

    def emit(self, record: logging.LogRecord) -> None:
        assert isinstance(record.args, tuple)
        self.ports.append(int(str(record.args[0]).rsplit(":", 1)[1]))


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[_Lines, list[tuple[Any, ...]]]]:
    lines = _Lines()
    access = logging.getLogger("uvicorn.access")
    level = access.level
    access.addHandler(lines)
    access.setLevel(logging.INFO)
    spans: list[tuple[Any, ...]] = []
    monkeypatch.setattr(otel_setup, "record_served", lambda *traced: spans.append(traced))
    try:
        yield lines, spans
    finally:
        access.removeHandler(lines)
        access.setLevel(level)


@pytest.fixture
def serving() -> tuple[http_graphql._Serving, _Adapter]:
    facts = http_graphql._ServerFacts(dated=True, headers=(), access_log=True)
    served = http_graphql._Serving(facts)
    adapter = _Adapter()
    served.adapter = adapter  # type: ignore[assignment]
    return served, adapter


def _held_lock(key: str) -> Any:
    lock = app_module._rebuild_lock_of(key)
    asyncio.run(lock.acquire())
    return lock


def test_a_build_of_any_runtime_is_seen() -> None:
    assert not model_reload.building_a_model()
    lock = _held_lock("rule-save-under-reads/staging")
    try:
        assert model_reload.building_a_model()
    finally:
        lock.release()
    assert not model_reload.building_a_model()


def test_log_lines_and_spans_wait_for_the_build(serving, written) -> None:
    served, adapter = serving
    lines, spans = written
    adapter.answered(600)
    lock = _held_lock("rule-save-under-reads/prod")
    try:
        served._settle(None)
        adapter.answered(100, start=600)
        served._settle(None)
        assert lines.ports == [] and spans == []
    finally:
        lock.release()
    served._settle(None)
    # Every one, once, in the order answered.
    assert lines.ports == [40000 + i for i in range(700)]
    assert [span[1] for span in spans] == list(range(700))


def test_a_build_beginning_stops_the_writing(serving, written, monkeypatch) -> None:
    served, adapter = serving
    lines, _spans = written
    adapter.answered(5 * http_graphql._WRITTEN_AT_ONCE)
    looks = iter([False, True])
    monkeypatch.setattr(model_reload, "building_a_model", lambda: next(looks, True))
    served._settle(None)
    # One batch, then the build that began is seen and the rest wait.
    assert len(lines.ports) == http_graphql._WRITTEN_AT_ONCE


def test_everything_is_written_when_the_adapter_stops(serving, written) -> None:
    served, adapter = serving
    lines, spans = written
    adapter.answered(300)
    lock = _held_lock("rule-save-under-reads/stop")
    try:
        served._settle(None, last=True)
    finally:
        lock.release()
    assert len(lines.ports) == 300 and len(spans) == 300
