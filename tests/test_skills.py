import json
import math
import time

import pytest

from robot_whisperer.config import TurretConfig
from robot_whisperer.driver import SimTurret
from robot_whisperer.skills import Skills, TargetView, ToolError, format_angles, format_state_line


@pytest.fixture
def skills(running_turret: SimTurret) -> Skills:
    return Skills(running_turret, running_turret, TurretConfig(), running_turret.reset_targets)


def test_format_state_line_exact() -> None:
    targets = [
        TargetView("red", 30, 0.2, 9.0, True),
        TargetView("green", -15, -2, 12, False),
        TargetView("blue", -45, 13, 8.3, True),
        TargetView("yellow", 60, 2, 14, False),
    ]
    assert format_state_line(12, 3, False, targets) == (
        "[state] aim right 12°, up 3° · e-stop off · standing: red (right 30°, up 0°, 9.0 m), "
        "blue (left 45°, up 13°, 8.3 m) · down: green, yellow"
    )


def test_format_state_line_empty_and_estop() -> None:
    assert format_state_line(0, 0, True, []) == (
        "[state] aim right 0°, up 0° · e-stop ENGAGED · standing: none · down: none"
    )


def test_format_angles_signs() -> None:
    assert format_angles(-4, -2) == "left 4°, down 2°"
    assert format_angles(0, 0) == "right 0°, up 0°"
    assert format_angles(-0.3, 0.2) == "right 0°, up 0°"
    assert format_angles(30, 1.23, decimals=1) == "right 30.0°, up 1.2°"
    assert format_angles(190, 0) == "left 170°, up 0°"
    assert format_angles(-370, 0) == "left 10°, up 0°"


def test_tool_schemas_shape(skills: Skills) -> None:
    schemas = skills.tool_schemas()
    names = [schema["function"]["name"] for schema in schemas]
    assert names == ["move_by", "move_to", "aim_at_target", "fire", "reset_targets"]
    move = schemas[0]["function"]["parameters"]
    assert move["required"] == ["right_deg", "up_deg"]
    assert move["properties"]["speed"]["enum"] == ["slow", "normal", "fast"]
    aim = schemas[2]["function"]["parameters"]
    assert aim["properties"]["target"]["enum"] == ["red", "green", "blue", "yellow"]
    assert all(
        schema["function"]["parameters"]["additionalProperties"] is False for schema in schemas
    )
    assert "$defs" not in json.dumps(schemas)
    assert "$ref" not in json.dumps(schemas)


def test_move_by_converts_signs(skills: Skills, running_turret: SimTurret) -> None:
    skills.execute("move_by", {"right_deg": 10, "up_deg": 5})
    state = running_turret.state()
    assert state.goal_pan == pytest.approx(math.radians(-10))
    assert state.goal_tilt == pytest.approx(math.radians(5))


def test_move_by_is_relative(skills: Skills) -> None:
    skills.execute("move_by", {"right_deg": 10, "up_deg": 5})
    assert skills.execute("move_by", {"right_deg": 10, "up_deg": 5}) == "now at right 20°, up 10°"


def test_a_long_slow_turn_gets_the_time_it_needs(running_turret: SimTurret) -> None:
    impatient = TurretConfig(move_timeout_s=0.05)
    skills = Skills(running_turret, running_turret, impatient, running_turret.reset_targets)
    result = skills.execute("move_by", {"right_deg": 360, "up_deg": 0, "speed": "slow"})
    assert result == "now at right 0°, up 0°"


def test_move_to_clamps_tilt_and_says_so(skills: Skills) -> None:
    result = skills.execute("move_to", {"right_deg": 0, "up_deg": 90})
    assert result == "now at right 0°, up 60° (clamped to limits)"


def test_keeps_turning_past_half_a_turn(skills: Skills) -> None:
    assert skills.execute("move_by", {"right_deg": 180, "up_deg": 0}) == "now at right 180°, up 0°"
    assert skills.execute("move_by", {"right_deg": 15, "up_deg": 0}) == "now at left 165°, up 0°"


def test_move_to_takes_the_shortest_way_around(skills: Skills, running_turret: SimTurret) -> None:
    skills.execute("move_to", {"right_deg": 170, "up_deg": 0})
    before = running_turret.state().goal_pan
    assert skills.execute("move_to", {"right_deg": -170, "up_deg": 0}) == "now at left 170°, up 0°"
    assert abs(math.degrees(running_turret.state().goal_pan - before)) == pytest.approx(20)


def test_aim_takes_the_shortest_way_around(skills: Skills, running_turret: SimTurret) -> None:
    skills.execute("move_by", {"right_deg": 360, "up_deg": 0})
    skills.execute("aim_at_target", {"target": "red"})
    assert math.degrees(running_turret.state().goal_pan) == pytest.approx(-390, abs=0.5)
    assert skills.execute("fire", {}) == "hit red"


def test_invalid_arguments(skills: Skills) -> None:
    with pytest.raises(ToolError, match=r"^invalid arguments"):
        skills.execute("move_by", {"right_deg": "abc", "up_deg": 1})
    with pytest.raises(ToolError, match=r"^invalid arguments"):
        skills.execute("move_by", {"right_deg": 1})
    with pytest.raises(ToolError, match=r"^invalid arguments"):
        skills.execute("fire", {"power": 9})
    assert skills.execute("move_by", {"right_deg": "15", "up_deg": 0}) == "now at right 15°, up 0°"


def test_unknown_tool_and_target(skills: Skills) -> None:
    with pytest.raises(ToolError, match=r"^unknown tool 'teleport'$"):
        skills.execute("teleport", {})
    with pytest.raises(
        ToolError, match=r"^unknown target 'purple' \(targets: red, green, blue, yellow\)$"
    ):
        skills.execute("aim_at_target", {"target": "purple"})


@pytest.mark.parametrize("name", ["red", "green", "blue", "yellow"])
def test_aim_and_fire_knocks_down_every_target(
    skills: Skills, running_turret: SimTurret, name: str
) -> None:
    assert skills.execute("aim_at_target", {"target": name}).startswith(f"aimed at {name}: ")
    assert skills.execute("fire", {}) == f"hit {name}"
    deadline = time.monotonic() + 5
    while any(t.name == name and t.standing for t in running_turret.targets()):
        assert time.monotonic() < deadline, f"{name} was hit but is still standing"
        time.sleep(0.01)


def test_miss_reports_the_closest_target(skills: Skills) -> None:
    skills.execute("aim_at_target", {"target": "red"})
    skills.execute("move_by", {"right_deg": 5, "up_deg": 0})
    assert skills.execute("fire", {}).startswith("miss: passed ")


def test_shot_cap_and_cooldown(skills: Skills) -> None:
    started = time.monotonic()
    for _ in range(5):
        skills.execute("fire", {})
    assert time.monotonic() - started >= 4 * 0.3
    with pytest.raises(ToolError, match=r"^shot limit reached \(5 per command\)$"):
        skills.execute("fire", {})
    skills.begin_turn()
    skills.execute("fire", {})


def test_estop_blocks_tools(skills: Skills, running_turret: SimTurret) -> None:
    running_turret.set_estop(True)
    for name, arguments in [("move_by", {"right_deg": 5, "up_deg": 0}), ("fire", {})]:
        with pytest.raises(ToolError, match=r"^e-stop engaged; the operator must release it$"):
            skills.execute(name, arguments)


def test_state_line_reports_turret_and_targets(skills: Skills) -> None:
    skills.execute("move_to", {"right_deg": -20, "up_deg": 5})
    line = skills.state_line()
    assert line.startswith(
        "[state] aim left 20°, up 5° · e-stop off · standing: red (right 30°, up 0°, 9.0 m)"
    )
    assert line.endswith("· down: none")


def test_reset_targets(skills: Skills, running_turret: SimTurret) -> None:
    skills.execute("aim_at_target", {"target": "red"})
    skills.execute("fire", {})
    time.sleep(0.5)
    assert skills.execute("reset_targets", {}) == "all targets standing"
    time.sleep(0.2)
    assert all(target.standing for target in running_turret.targets())


@pytest.mark.parametrize("bad", ["nan", float("nan"), "inf", float("-inf")])
def test_non_finite_angles_are_rejected(
    skills: Skills, running_turret: SimTurret, bad: object
) -> None:
    with pytest.raises(ToolError, match=r"^invalid arguments"):
        skills.execute("move_to", {"right_deg": bad, "up_deg": 0})
    assert skills.execute("move_to", {"right_deg": 10, "up_deg": 0}) == "now at right 10°, up 0°"
