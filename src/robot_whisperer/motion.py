from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


class SetpointGenerator:
    """Servo-style setpoints: per-axis trapezoidal velocity profiles within velocity and
    acceleration limits. A move that starts from rest is time-scaled so all axes arrive together."""

    def __init__(self, start: Sequence[float], max_acc: float) -> None:
        self._position: Vector = np.array(start, dtype=float)
        self._velocity: Vector = np.zeros_like(self._position)
        self._goal: Vector = self._position.copy()
        self._max_acc = max_acc
        self._axis_max_vel: Vector = np.zeros_like(self._position)
        self._axis_max_acc: Vector = np.full_like(self._position, max_acc)
        self._stopping = False

    @property
    def position(self) -> Vector:
        return self._position.copy()

    @property
    def velocity(self) -> Vector:
        return self._velocity.copy()

    @property
    def goal(self) -> Vector:
        return self._goal.copy()

    @property
    def at_rest(self) -> bool:
        return bool(np.array_equal(self._position, self._goal) and not self._velocity.any())

    def set_goal(self, goal: Sequence[float], max_vel: float) -> None:
        self._stopping = False
        self._goal = np.array(goal, dtype=float)
        distance = np.abs(self._goal - self._position)
        if self._velocity.any() or not distance.any():
            scale = np.ones_like(distance)
        else:
            scale = distance / distance.max()
        self._axis_max_vel = max_vel * scale
        self._axis_max_acc = self._max_acc * scale

    def stop(self) -> None:
        """Decelerate every axis at full acceleration and hold wherever it comes to rest."""
        self._stopping = True
        self._axis_max_acc = np.full_like(self._position, self._max_acc)

    def step(self, dt: float) -> Vector:
        max_change = self._axis_max_acc * dt
        if self._stopping:
            self._velocity -= np.clip(self._velocity, -max_change, max_change)
            self._position += self._velocity * dt
            if not self._velocity.any():
                self._goal = self._position.copy()
                self._stopping = False
            return self.position

        error = self._goal - self._position
        distance = np.abs(error)
        # Fastest speed from which decelerating by max_change per step still stops exactly on goal.
        braking_speed = np.sqrt((max_change / 2) ** 2 + 2 * self._axis_max_acc * distance)
        braking_speed -= max_change / 2
        speed = np.minimum.reduce([self._axis_max_vel, braking_speed, distance / dt])
        self._velocity += np.clip(np.sign(error) * speed - self._velocity, -max_change, max_change)
        self._position += self._velocity * dt

        landed = (np.abs(self._goal - self._position) < 1e-9) & (np.abs(self._velocity) < 1e-10)
        self._position[landed] = self._goal[landed]
        self._velocity[landed] = 0.0
        return self.position
