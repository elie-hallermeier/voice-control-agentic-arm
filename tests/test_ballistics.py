import math

import numpy as np
import pytest

from robot_whisperer.ballistics import aim_solution, line_of_sight, muzzle_position

PIVOT = np.array([0.0, 0.0, 1.3])
BARREL_LENGTH = 0.95
MUZZLE_SPEED = 40.0
GRAVITY = 9.81


def target_at(right_deg: float, distance: float, height: float) -> np.ndarray:
    bearing = math.radians(-right_deg)
    return np.array([distance * math.cos(bearing), distance * math.sin(bearing), height])


TARGETS = {
    "red": target_at(30, 9, 1.3),
    "green": target_at(-15, 12, 0.9),
    "blue": target_at(-45, 8, 3.3),
    "yellow": target_at(60, 14, 1.8),
    "far": target_at(10, 30, 1.0),
}


def test_line_of_sight_signs() -> None:
    pan, tilt = line_of_sight(np.array([10.0, -10.0, 1.3]), PIVOT)
    assert pan == pytest.approx(-math.pi / 4)
    assert tilt == pytest.approx(0.0)
    _, tilt_up = line_of_sight(np.array([5.0, 0.0, 6.3]), PIVOT)
    assert tilt_up == pytest.approx(math.pi / 4)


@pytest.mark.parametrize("name", TARGETS)
def test_aim_hits_target(name: str) -> None:
    target = TARGETS[name]
    solution = aim_solution(target, PIVOT, BARREL_LENGTH, MUZZLE_SPEED, GRAVITY)
    assert solution is not None
    pan, tilt = solution
    muzzle = muzzle_position(PIVOT, pan, tilt, BARREL_LENGTH)
    direction = (muzzle - PIVOT) / BARREL_LENGTH
    times = np.linspace(0, 3, 30001)
    path = (
        muzzle
        + np.outer(times, direction * MUZZLE_SPEED)
        + np.outer(times**2, [0, 0, -GRAVITY / 2])
    )
    assert np.min(np.linalg.norm(path - target, axis=1)) < 0.01


def test_unreachable_returns_none() -> None:
    assert aim_solution(target_at(0, 500, 1.3), PIVOT, BARREL_LENGTH, MUZZLE_SPEED, GRAVITY) is None
