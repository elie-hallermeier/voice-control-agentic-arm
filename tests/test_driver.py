import math
import threading
import time

import pytest

from robot_whisperer.driver import EStopEngaged, SimTurret


def wait_for(condition, timeout: float = 5.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.001)


def test_move_to_settles_within_tolerance(running_turret: SimTurret) -> None:
    running_turret.move_to(math.radians(-45), math.radians(20))
    assert running_turret.wait_until_settled(5.0)
    state = running_turret.state()
    assert not state.moving
    assert math.degrees(state.pan) == pytest.approx(-45, abs=0.5)
    assert math.degrees(state.tilt) == pytest.approx(20, abs=0.5)


def test_tilt_is_clamped_but_pan_is_not(running_turret: SimTurret) -> None:
    running_turret.move_to(math.radians(-200), math.radians(90))
    assert running_turret.wait_until_settled(8.0)
    state = running_turret.state()
    assert state.goal_pan == pytest.approx(math.radians(-200))
    assert state.goal_tilt == pytest.approx(math.radians(60))
    assert math.degrees(state.pan) == pytest.approx(-200, abs=0.5)


def test_stop_halts_between_start_and_goal(running_turret: SimTurret) -> None:
    running_turret.move_to(math.radians(150), 0.0)
    wait_for(lambda: running_turret.state().pan > math.radians(30))
    running_turret.stop()
    assert running_turret.wait_until_settled(5.0)
    assert 30 < math.degrees(running_turret.state().pan) < 150


def test_estop_latches(running_turret: SimTurret) -> None:
    running_turret.set_estop(True)
    with pytest.raises(EStopEngaged):
        running_turret.move_to(0.5, 0.0)
    with pytest.raises(EStopEngaged):
        running_turret.fire()
    assert running_turret.state().estop
    running_turret.set_estop(False)
    running_turret.move_to(0.5, 0.0)
    assert running_turret.wait_until_settled(5.0)


def test_fire_handle_resolves(running_turret: SimTurret) -> None:
    assert running_turret.fire().wait(5.0) is not None


def test_state_is_safe_from_other_threads(running_turret: SimTurret) -> None:
    running_turret.move_to(math.radians(90), math.radians(30))
    bad_states = []

    def read_states() -> None:
        for _ in range(1000):
            state = running_turret.state()
            if not (math.isfinite(state.pan) and math.isfinite(state.tilt)):
                bad_states.append(state)

    reader = threading.Thread(target=read_states)
    reader.start()
    reader.join(timeout=10)
    assert not bad_states


def test_perception(running_turret: SimTurret) -> None:
    assert {target.name for target in running_turret.targets()} == {
        "red",
        "green",
        "blue",
        "yellow",
    }
    assert running_turret.pivot() == pytest.approx([0, 0, 1.3])
    assert running_turret.barrel_length() == pytest.approx(1.16)


def test_non_finite_goal_is_refused(running_turret: SimTurret) -> None:
    with pytest.raises(ValueError, match="finite"):
        running_turret.move_to(math.nan, 0.0)
    running_turret.move_to(math.radians(10), 0.0)
    assert running_turret.wait_until_settled(5.0)
