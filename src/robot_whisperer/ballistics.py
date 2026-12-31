"""Aiming math in REP-103 frames: pan is positive to the left, tilt is positive up, radians."""

import math

import numpy as np
from numpy.typing import NDArray

Point = NDArray[np.float64]


def barrel_direction(pan: float, tilt: float) -> Point:
    return np.array(
        [math.cos(tilt) * math.cos(pan), math.cos(tilt) * math.sin(pan), math.sin(tilt)]
    )


def line_of_sight(point: Point, pivot: Point) -> tuple[float, float]:
    offset = point - pivot
    pan = math.atan2(offset[1], offset[0])
    tilt = math.atan2(offset[2], math.hypot(offset[0], offset[1]))
    return pan, tilt


def muzzle_position(pivot: Point, pan: float, tilt: float, barrel_length: float) -> Point:
    return pivot + barrel_length * barrel_direction(pan, tilt)


def aim_solution(
    target: Point, pivot: Point, barrel_length: float, speed: float, gravity: float = 9.81
) -> tuple[float, float] | None:
    """Pan and tilt whose low-arc shot from the muzzle passes through `target`, or None when the
    target is out of range. Iterates because the muzzle moves with the tilt."""
    pan, tilt = line_of_sight(target, pivot)
    for _ in range(5):
        offset = target - muzzle_position(pivot, pan, tilt, barrel_length)
        horizontal = math.hypot(offset[0], offset[1])
        height = offset[2]
        discriminant = speed**4 - gravity * (gravity * horizontal**2 + 2 * height * speed**2)
        if discriminant < 0:
            return None
        tilt = math.atan((speed**2 - math.sqrt(discriminant)) / (gravity * horizontal))
    return pan, tilt
