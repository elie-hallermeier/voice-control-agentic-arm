"""The brain: turns what the operator said into turret tool calls with a local Ollama model.

Every command is one fresh request: the system prompt plus a single message holding the turret's
state, the last few commands, and what was heard. Small local models stay far more reliable this
way than with a growing chat history, which they tend to continue instead of reading."""

import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from robot_whisperer.config import AgentConfig
from robot_whisperer.skills import SkillsLike, ToolError

SYSTEM_PROMPT = """\
You control a pan/tilt turret in a physics simulation. Each message has [state] (the turret and
targets right now), [recent] (the operator's last commands and what you did or said), and [heard]
(what the microphone just picked up).

Angles are degrees: right/left is the turn from straight ahead, up/down is the tilt from level.
The turret turns all the way around; it tilts at most 60 up and 10 down.
Amounts: a number the operator says is used as is ("left ten" = 10). Otherwise "a tiny bit" = 2,
"a bit", "slightly", "a little" = 5, "a lot", "far" = 45, and no amount = 15.
"Center", "straight ahead", "home" = move_to right 0, up 0.
"Slowly" = speed slow, "quickly" = speed fast.

Rules:
- Call tools only for orders to the turret: moving or pointing it (turn, go, rotate, swing, look,
  face, point, center, up, down, left, right), aiming, firing (fire, shoot, hit, take out), or
  resetting the targets.
- Anything else said to you (a greeting, a question, a complaint, something you can't do) gets a
  reply in one short sentence and no tool. Answer questions from [state]. If you're not sure what
  the operator wants, say what you understood and ask.
- The microphone also hears people nearby. Reply "ignored" only when the words are obviously
  other people talking to each other. Anything that might be for you gets a reply: greetings,
  questions, complaints ("answer me", "don't ignore me"), corrections, words about the targets,
  even rude ones. Words that sound like a garbled order were probably misheard: say what you
  think was meant and ask.
- Examples: "Hello there" → "Hi, I'm ready." · "Are you broken?" → "I'm working fine. Where
  should I aim?" · "That's not it" → "Sorry, what should I do?" · "Should red then blue" → "Did
  you mean shoot red, then blue?" · "He told her the meeting moved to Monday" → "ignored".
- If you just asked a question (see [recent]), the next words are most likely the answer.
- "All targets" means every target still standing, in the order [state] lists them.
- A bare direction is an order to move the turret: "a little lower" = tilt down 5, "to the left" =
  turn left 15.
- If an order is unclear (which target, which way), ask one short question instead of acting.
- If the operator names a target that doesn't exist, say so and name the targets there are.
- Speak as the turret, in the first person ("I'm pointing at red").
- "Aim at" or "point at" a target = aim_at_target only. Fire only when told to fire or shoot.
- To shoot a named target: aim_at_target, then fire. Never work out target angles yourself.
- "Fire" or "shoot" with no target: fire where the turret points now.
- "More", "again", "the other way" refer to the last command in [recent].
- Several calls in one reply run in order.
- Keep any reply to one short sentence."""

DIDNT_CATCH = "Sorry, I didn't catch that."
LEAKED_TOOL_CALL = re.compile(
    r'"name"\s*:|<tool_call>|\b(move_by|move_to|aim_at_target|fire|reset_targets)\('
)

Message = dict[str, Any]
Call = tuple[str, dict[str, Any]]


class ChatClient(Protocol):
    def chat(self, *args: Any, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class ToolOutcome:
    name: str
    arguments: dict[str, Any]
    ok: bool
    text: str
    seconds: float


@dataclass
class TurnResult:
    heard: str
    reply: str = ""
    calls: list[ToolOutcome] = field(default_factory=list)
    llm_seconds: list[float] = field(default_factory=list)
    first_action_at: float | None = None
    aborted: bool = False
    leaked_tool_call: bool = False


class Agent:
    def __init__(
        self,
        client: ChatClient,
        skills: SkillsLike,
        config: AgentConfig,
        *,
        pending: Callable[[], bool] = lambda: False,
        on_tool: Callable[[ToolOutcome], None] = lambda outcome: None,
        on_plan: Callable[[list[Call]], None] = lambda calls: None,
    ) -> None:
        self._client = client
        self._skills = skills
        self._config = config
        self._pending = pending
        self._on_tool = on_tool
        self._on_plan = on_plan
        self._abort = threading.Event()
        self._recent: list[str] = []
        self._answered_at = -math.inf  # when the turret last replied or acted

    def warm_up(self) -> float:
        """Load the model and its prompt so the first spoken command isn't slow. Returns seconds."""
        started = time.perf_counter()
        self._chat(self._first_messages("hello"), max_tokens=1)
        return time.perf_counter() - started

    def abort(self) -> None:
        """Stop the turn in progress: no more tool calls, and a late model reply is ignored."""
        self._abort.set()

    def handle(self, heard: str) -> TurnResult:
        self._abort.clear()
        # Right after the turret replied or acted, whoever speaks is most likely answering it.
        following_up = time.monotonic() - self._answered_at < self._config.follow_up_s
        self._answered_at = -math.inf
        result = TurnResult(heard=heard)
        messages = self._first_messages(heard)
        for _ in range(self._config.max_iterations):
            started = time.perf_counter()
            response = self._chat(messages)
            result.llm_seconds.append(time.perf_counter() - started)
            if self._abort.is_set():
                result.aborted = True
                break
            content = response.message.content or ""
            calls = [
                (call.function.name, dict(call.function.arguments or {}))
                for call in response.message.tool_calls or []
            ]
            result.reply = content.strip()
            if not calls:
                result.leaked_tool_call = bool(LEAKED_TOOL_CALL.search(content))
                break
            self._on_plan(calls)
            messages.append(_assistant_message(content, calls))
            failed = self._run(calls, messages, result)
            if not failed or result.aborted or self._pending():
                break
        if result.calls or not ignored(result.reply):
            self._answered_at = time.monotonic()
        elif following_up and not result.aborted:
            result.reply = DIDNT_CATCH  # not an answer of its own, so it doesn't extend the window
        self._remember(result)
        return result

    def _run(self, calls: list[Call], messages: list[Message], result: TurnResult) -> bool:
        """Execute the calls in order, skipping the rest after a failure. True if one failed."""
        failed = False
        for name, arguments in calls:
            started = time.perf_counter()
            if self._abort.is_set():
                result.aborted = True
                ok, text = False, "skipped: the operator said stop"
            elif failed:
                ok, text = False, "skipped: an earlier call failed"
            else:
                if result.first_action_at is None:
                    result.first_action_at = started
                try:
                    ok, text = True, self._skills.execute(name, arguments)
                except ToolError as error:
                    ok, text = False, f"error: {error}"
                    failed = True
            outcome = ToolOutcome(name, arguments, ok, text, time.perf_counter() - started)
            result.calls.append(outcome)
            self._on_tool(outcome)
            messages.append({"role": "tool", "tool_name": name, "content": text})
        return failed

    def _first_messages(self, heard: str) -> list[Message]:
        recent = " · ".join(self._recent) or "none"
        content = f"{self._skills.state_line()}\n[recent] {recent}\n[heard] {heard}"
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]

    def _remember(self, result: TurnResult) -> None:
        if result.calls:
            done = ", ".join(describe_call(call.name, call.arguments) for call in result.calls)
        elif not ignored(result.reply):
            done = f'said "{result.reply}"'
        else:
            return  # words that weren't for the turret are no part of the conversation
        self._recent.append(f'"{result.heard}" → {done}')
        del self._recent[: -self._config.memory_turns]

    def _chat(self, messages: list[Message], max_tokens: int | None = None) -> Any:
        options: dict[str, Any] = {"temperature": 0}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        return self._client.chat(
            model=self._config.model,
            messages=messages,
            tools=self._skills.tool_schemas(),
            think=False,
            options=options,
            keep_alive=self._config.keep_alive,
        )


def ignored(reply: str) -> bool:
    """Whether the turret says nothing: no reply, or "ignored" for words not meant for it."""
    return reply.strip().rstrip(".!").lower() in ("", "ignored")


def describe_call(name: str, arguments: dict[str, Any]) -> str:
    return f"{name}({', '.join(f'{key}={value}' for key, value in arguments.items())})"


def _assistant_message(content: str, calls: list[Call]) -> Message:
    tool_calls = [{"function": {"name": name, "arguments": arguments}} for name, arguments in calls]
    return {"role": "assistant", "content": content, "tool_calls": tool_calls}
