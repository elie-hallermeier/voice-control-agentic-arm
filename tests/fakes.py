"""Test doubles shared by the agent, app and eval tests."""

import copy
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

from robot_whisperer.skills import ToolError


def reply(text: str) -> SimpleNamespace:
    return SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))


def tool_calls(*calls: tuple[str, dict[str, Any]], text: str = "") -> SimpleNamespace:
    made = [
        SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))
        for name, arguments in calls
    ]
    return SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=made))


class ScriptedClient:
    """Answers chat requests from a script; records every request."""

    def __init__(self, *responses: SimpleNamespace, default: SimpleNamespace | None = None) -> None:
        self.responses = list(responses)
        self.default = default or reply("done")
        self.requests: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(copy.deepcopy(kwargs))
        return self.responses.pop(0) if self.responses else self.default


class FakeSkills:
    def __init__(self, on_execute: Callable[[str], None] = lambda name: None) -> None:
        self.on_execute = on_execute
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.failures: dict[str, str] = {}

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": "fire", "parameters": {}}}]

    def state_line(self) -> str:
        return "[state] test"

    def begin_turn(self) -> None:
        pass

    def execute(self, name: str, arguments: Mapping[str, Any]) -> str:
        self.executed.append((name, dict(arguments)))
        self.on_execute(name)
        if name in self.failures:
            raise ToolError(self.failures[name])
        return f"{name} ok"
