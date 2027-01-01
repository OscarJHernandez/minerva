"""A setting that is documented, or that the chat uses, reaches every way of running Minerva."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest
from minerva_api.agent.limits import server_limits
from minerva_api.settings import Settings

ROOT = Path(__file__).parents[3]
NAME = re.compile(r"^(MINERVA_(?:AGENT|LLM)_\w+)=(.*)$", re.MULTILINE)


def test_compose_forwards_every_documented_setting_with_its_default() -> None:
    documented = dict(NAME.findall((ROOT / ".env.example").read_text()))
    forwarded = {
        name: default
        for name, same, default in re.findall(
            r"^\s+(MINERVA_\w+): \$\{(\w+):-(.*)\}$",
            (ROOT / "docker-compose.yml").read_text(),
            re.MULTILINE,
        )
        if name == same
    }
    assert len([n for n in documented if n.startswith("MINERVA_AGENT_")]) >= 14
    assert {n: forwarded.get(n) for n in documented} == documented


def test_the_example_file_gives_the_defaults_of_the_code() -> None:
    documented = dict(NAME.findall((ROOT / ".env.example").read_text()))
    for name, value in documented.items():
        if name.startswith("MINERVA_AGENT_"):
            default = Settings.model_fields[name.removeprefix("MINERVA_").lower()].default
            assert type(default)(value == "true" if isinstance(default, bool) else value) == default


def test_the_switches_that_cost_calls_need_thinking_on_the_own_host() -> None:
    settings = Settings.model_construct(agent_answer_twice=True)
    own, cloud = (server_limits(settings, think=True, own_host=h) for h in (True, False))
    assert own.second_look and own.use_time_left and own.answer_twice and own.keep_reasoning
    assert not (cloud.second_look or cloud.use_time_left or cloud.answer_twice)
    plain = server_limits(settings, think=False)
    assert not (plain.second_look or plain.use_time_left or plain.answer_twice)
    assert (plain.max_seconds, own.max_seconds) == (180, 600)


def test_the_tutoring_runs_use_the_limits_of_the_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    from minerva_api.agent.evaluation import cli
    from minerva_api.tutorqa.minerva import inprocess_ollama

    monkeypatch.setattr(cli, "model_identity", lambda *_: None)
    got = inprocess_ollama("http://localhost:9", "m", think=True, max_seconds=300).limits
    assert got == replace(server_limits(think=True), max_steps=8, max_seconds=300)
