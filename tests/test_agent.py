from fakes import FakeSkills, ScriptedClient, reply, tool_calls

from robot_whisperer.agent import DIDNT_CATCH, SYSTEM_PROMPT, Agent
from robot_whisperer.config import AgentConfig

CONFIG = AgentConfig()


def user_message(request: dict) -> str:  # type: ignore[type-arg]
    return [m for m in request["messages"] if m["role"] == "user"][-1]["content"]


def failing_skills(name: str, error: str) -> FakeSkills:
    skills = FakeSkills()
    skills.failures[name] = error
    return skills


def test_request_is_one_fresh_message() -> None:
    client = ScriptedClient(reply("ok"))
    skills = FakeSkills()
    Agent(client, skills, CONFIG).handle("go left")
    request = client.requests[0]
    assert request["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "[state] test\n[recent] none\n[heard] go left"},
    ]
    assert request["model"] == CONFIG.model
    assert request["think"] is False
    assert request["options"]["temperature"] == 0
    assert request["keep_alive"] == CONFIG.keep_alive
    assert request["tools"] == skills.tool_schemas()


def test_multiple_calls_run_in_order_without_follow_up() -> None:
    client = ScriptedClient(
        tool_calls(("aim_at_target", {"target": "red"}), ("fire", {}), text="On it.")
    )
    skills = FakeSkills()
    result = Agent(client, skills, CONFIG).handle("shoot the red one")
    assert skills.executed == [("aim_at_target", {"target": "red"}), ("fire", {})]
    assert [call.name for call in result.calls] == ["aim_at_target", "fire"]
    assert result.reply == "On it."
    assert len(client.requests) == 1


def test_failed_call_skips_rest_and_asks_model_again() -> None:
    client = ScriptedClient(tool_calls(("aim_at_target", {"target": "purple"}), ("fire", {})))
    skills = failing_skills("aim_at_target", "unknown target 'purple'")
    result = Agent(client, skills, CONFIG).handle("shoot the purple one")
    assert skills.executed == [("aim_at_target", {"target": "purple"})]
    assert [(call.name, call.ok) for call in result.calls] == [
        ("aim_at_target", False),
        ("fire", False),
    ]
    follow_up = client.requests[1]["messages"]
    assert follow_up[-2:] == [
        {"role": "tool", "tool_name": "aim_at_target", "content": "error: unknown target 'purple'"},
        {"role": "tool", "tool_name": "fire", "content": "skipped: an earlier call failed"},
    ]
    assert follow_up[-3]["tool_calls"][0]["function"] == {
        "name": "aim_at_target",
        "arguments": {"target": "purple"},
    }


def test_unknown_tool_and_bad_args_do_not_crash() -> None:
    client = ScriptedClient(tool_calls(("teleport", {}), ("move_by", {"right_deg": "abc"})))
    result = Agent(client, failing_skills("teleport", "unknown tool 'teleport'"), CONFIG).handle(
        "beam me up"
    )
    assert [call.ok for call in result.calls] == [False, False]


def test_iteration_cap_when_every_round_fails() -> None:
    client = ScriptedClient(default=tool_calls(("fire", {})))
    Agent(client, failing_skills("fire", "jammed"), CONFIG).handle("keep firing")
    assert len(client.requests) == CONFIG.max_iterations


def test_abort_stops_turn() -> None:
    client = ScriptedClient(tool_calls(("move_by", {"right_deg": 90, "up_deg": 0}), ("fire", {})))
    skills = FakeSkills()
    agent = Agent(client, skills, CONFIG)
    skills.on_execute = lambda name: agent.abort()
    result = agent.handle("swing right and fire")
    assert result.aborted
    assert skills.executed == [("move_by", {"right_deg": 90, "up_deg": 0})]
    assert [call.text for call in result.calls][1] == "skipped: the operator said stop"


def test_pending_speech_skips_the_follow_up() -> None:
    client = ScriptedClient(tool_calls(("fire", {})))
    Agent(client, failing_skills("fire", "jammed"), CONFIG, pending=lambda: True).handle("fire")
    assert len(client.requests) == 1


def test_leaked_tool_call_detected() -> None:
    client = ScriptedClient(reply('{"name": "fire", "arguments": {}}'))
    skills = FakeSkills()
    result = Agent(client, skills, CONFIG).handle("fire")
    assert result.leaked_tool_call
    assert skills.executed == []


def test_recent_line_lists_the_last_commands_but_not_chatter() -> None:
    client = ScriptedClient(
        tool_calls(("move_by", {"right_deg": 5, "up_deg": 5})),
        reply("ignored"),
        tool_calls(("aim_at_target", {"target": "red"}), ("fire", {})),
        tool_calls(("reset_targets", {})),
        reply("ok"),
    )
    agent = Agent(client, FakeSkills(), AgentConfig(follow_up_s=0))
    for heard in ["go right a bit and up", "what a nice day", "shoot the red one", "reset", "more"]:
        agent.handle(heard)
    assert user_message(client.requests[-1]) == (
        '[state] test\n[recent] "go right a bit and up" → move_by(right_deg=5, up_deg=5) · '
        '"shoot the red one" → aim_at_target(target=red), fire() · '
        '"reset" → reset_targets()\n[heard] more'
    )


def test_warm_up_calls_model_once() -> None:
    client = ScriptedClient(reply(""))
    assert Agent(client, FakeSkills(), CONFIG).warm_up() >= 0
    assert len(client.requests) == 1
    assert client.requests[0]["keep_alive"] == CONFIG.keep_alive


def test_on_tool_reports_each_outcome_live() -> None:
    client = ScriptedClient(tool_calls(("fire", {}), ("fire", {})))
    reported = []
    Agent(client, FakeSkills(), CONFIG, on_tool=reported.append).handle("fire twice")
    assert [outcome.name for outcome in reported] == ["fire", "fire"]


def test_plan_is_announced_before_anything_runs() -> None:
    client = ScriptedClient(tool_calls(("aim_at_target", {"target": "red"}), ("fire", {})))
    events: list[object] = []
    skills = FakeSkills(on_execute=lambda name: events.append(("ran", name)))
    Agent(client, skills, CONFIG, on_plan=lambda calls: events.append(("plan", calls))).handle(
        "shoot red"
    )
    assert events[0] == ("plan", [("aim_at_target", {"target": "red"}), ("fire", {})])
    assert events[1:] == [("ran", "aim_at_target"), ("ran", "fire")]


def test_recent_line_includes_what_the_turret_said() -> None:
    client = ScriptedClient(reply("Which target should I shoot first?"), reply("ok"))
    agent = Agent(client, FakeSkills(), CONFIG)
    agent.handle("shoot all targets")
    agent.handle("blue then green")
    assert user_message(client.requests[-1]) == (
        '[state] test\n[recent] "shoot all targets" → said "Which target should I shoot first?"\n'
        "[heard] blue then green"
    )


def test_words_right_after_the_turret_acted_are_answered() -> None:
    client = ScriptedClient(tool_calls(("fire", {})), reply("ignored"), reply("ignored"))
    agent = Agent(client, FakeSkills(), CONFIG)
    agent.handle("fire")
    assert agent.handle("no he doesn't eat yellow").reply == DIDNT_CATCH
    assert agent.handle("what a nice day").reply == "ignored"  # the fallback doesn't chain


def test_chatter_stays_ignored_when_the_turret_has_not_just_spoken() -> None:
    client = ScriptedClient(reply("ignored"), tool_calls(("fire", {})), reply("ignored"))
    agent = Agent(client, FakeSkills(), AgentConfig(follow_up_s=0))
    assert agent.handle("what a nice day").reply == "ignored"
    agent.handle("fire")
    assert agent.handle("I'll fire him tomorrow").reply == "ignored"
