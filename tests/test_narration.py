import pytest

from robot_whisperer.agent import ToolOutcome, TurnResult
from robot_whisperer.narration import outcome, readback
from robot_whisperer.speech import split_stop


def done(name: str, text: str, ok: bool = True, **arguments: object) -> ToolOutcome:
    return ToolOutcome(name, dict(arguments), ok, text, 0.0)


@pytest.mark.parametrize(
    ("calls", "said"),
    [
        ([("move_by", {"right_deg": 15, "up_deg": 0})], "Turning right 15 degrees."),
        ([("move_by", {"right_deg": 0, "up_deg": -5})], "Tilting down 5 degrees."),
        ([("move_by", {"right_deg": -45, "up_deg": 5})], "Turning left 45 and up 5 degrees."),
        ([("move_to", {"right_deg": 0, "up_deg": 0})], "Centering."),
        ([("move_to", {"right_deg": -90, "up_deg": 0})], "Pointing left 90 degrees."),
        ([("move_to", {"right_deg": 30, "up_deg": 10})], "Pointing right 30 and up 10 degrees."),
        ([("aim_at_target", {"target": "red"}), ("fire", {})], "Aiming at red, firing."),
        ([("fire", {})], "Firing."),
        ([("reset_targets", {})], "Resetting the targets."),
    ],
)
def test_readback_says_what_it_is_about_to_do(calls: list, said: str) -> None:  # type: ignore[type-arg]
    assert readback(calls) == said


@pytest.mark.parametrize(
    ("calls", "said"),
    [
        ([done("fire", "hit red")], "Hit red."),
        ([done("fire", "miss: passed 0.4 m from blue")], "Missed, 40 centimeters from blue."),
        ([done("fire", "miss: nothing within 3 m")], "Missed."),
        (
            [
                done(
                    "aim_at_target",
                    "aimed at red: right 30.0°, up 1.2°, 9.0 m (red is already down)",
                )
            ],
            "Red is already down.",
        ),
        (
            [done("move_by", "error: e-stop engaged; the operator must release it", ok=False)],
            "The emergency lock is on.",
        ),
        (
            [done("aim_at_target", "error: unknown target 'purple' (targets: red)", ok=False)],
            "There's no purple target.",
        ),
        ([done("aim_at_target", "error: red is out of range", ok=False)], "Red is out of range."),
        (
            [done("fire", "error: shot limit reached (5 per command)", ok=False)],
            "That's the shot limit for one command.",
        ),
        (
            [done("move_to", "now at right 0°, up 60° (clamped to limits)")],
            "That's as far as it tilts.",
        ),
        ([done("move_by", "now at right 15°, up 0°")], None),
    ],
)
def test_outcome_reports_what_happened(calls: list, said: str | None) -> None:  # type: ignore[type-arg]
    assert outcome(TurnResult(heard="x", calls=calls)) == said


def test_outcome_speaks_answers_but_not_ignored_chatter() -> None:
    assert (
        outcome(TurnResult(heard="what is standing", reply="Green and blue.")) == "Green and blue."
    )
    assert outcome(TurnResult(heard="nice day", reply="ignored")) is None
    assert outcome(TurnResult(heard="nice day", reply="Ignored.")) is None


def test_turret_never_says_a_stop_word() -> None:
    lines = [
        readback([("move_by", {"right_deg": 15, "up_deg": 0})]),
        outcome(TurnResult(heard="x", calls=[done("fire", "error: e-stop engaged; x", ok=False)])),
    ]
    assert not any(split_stop(line or "")[0] for line in lines)
