import pytest
from fakes import ScriptedClient, reply, tool_calls

from robot_whisperer.agent import ToolOutcome
from robot_whisperer.config import AgentConfig
from robot_whisperer.eval import (
    EvalCase,
    EvalReport,
    ExpectedCall,
    RecordingSkills,
    load_cases,
    matches,
    run_eval,
)
from robot_whisperer.skills import ToolError


def outcome(name: str, **arguments: object) -> ToolOutcome:
    return ToolOutcome(name, dict(arguments), True, "ok", 0.0)


MOVE_RIGHT_UP = ExpectedCall("move_by", {"right_deg": [3, 8], "up_deg": [3, 8]})


def test_matches_ranges_and_order() -> None:
    assert matches([MOVE_RIGHT_UP], [outcome("move_by", right_deg=5, up_deg=5)])
    assert matches([MOVE_RIGHT_UP], [outcome("move_by", right_deg="5", up_deg=4.5)])
    assert not matches([MOVE_RIGHT_UP], [outcome("move_by", right_deg=15, up_deg=5)])
    aim_then_fire = [ExpectedCall("aim_at_target", {"target": "red"}), ExpectedCall("fire", {})]
    assert matches(aim_then_fire, [outcome("aim_at_target", target="red"), outcome("fire")])
    assert not matches(aim_then_fire, [outcome("fire"), outcome("aim_at_target", target="red")])
    assert not matches(aim_then_fire, [outcome("aim_at_target", target="blue"), outcome("fire")])


def test_matches_rejects_extra_calls() -> None:
    assert not matches([ExpectedCall("fire", {})], [outcome("fire"), outcome("fire")])


def test_non_command_with_call_counts_as_false_action() -> None:
    client = ScriptedClient(tool_calls(("fire", {})))
    report = run_eval(client, AgentConfig(), [EvalCase("what a nice day", ())])
    assert report.false_actions == 1
    assert not report.passed


def test_correct_answers_pass() -> None:
    client = ScriptedClient(tool_calls(("fire", {})), reply("ignored"))
    cases = [EvalCase("fire", (ExpectedCall("fire", {}),)), EvalCase("nice day", ())]
    report = run_eval(client, AgentConfig(), cases)
    assert report.pass_rate == 1.0
    assert report.passed


def test_report_gates() -> None:
    assert EvalReport(rows=[], pass_rate=0.9, false_actions=0, p50_s=1.0, p95_s=2.0).passed
    assert not EvalReport(rows=[], pass_rate=1.0, false_actions=1, p50_s=1.0, p95_s=2.0).passed
    assert not EvalReport(rows=[], pass_rate=0.89, false_actions=0, p50_s=1.0, p95_s=2.0).passed


def test_cases_file_loads() -> None:
    cases = load_cases()
    assert len(cases) == 41
    assert sum(1 for case in cases if not case.expect) == 15
    assert sum(1 for case in cases if case.reply) >= 8
    assert any(case.before for case in cases)


def test_recording_skills_use_the_real_argument_checks() -> None:
    skills = RecordingSkills()
    with pytest.raises(ToolError, match=r"^invalid arguments"):
        skills.execute("move_by", {"right_deg": "abc", "up_deg": 0})
    assert skills.execute("move_by", {"right_deg": 10, "up_deg": 5}) == "now at right 10°, up 5°"
    assert skills.execute("move_by", {"right_deg": 190, "up_deg": 0}) == "now at left 160°, up 5°"
    assert skills.execute("move_to", {"right_deg": 10, "up_deg": 5}) == "now at right 10°, up 5°"
    assert skills.state_line().startswith(
        "[state] aim right 10°, up 5° · e-stop off · standing: red"
    )
    assert skills.execute("aim_at_target", {"target": "red"}).startswith("aimed at red")
    assert skills.execute("fire", {}) == "hit red"


def test_a_case_can_require_a_reply() -> None:
    hello = [EvalCase("hi", (), reply=True)]
    assert run_eval(ScriptedClient(reply("ignored")), AgentConfig(), hello).pass_rate == 0.0
    assert run_eval(ScriptedClient(reply("Hi, ready.")), AgentConfig(), hello).pass_rate == 1.0
