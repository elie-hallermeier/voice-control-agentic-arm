"""Hardware abstraction: what the rest of the app may ask of a turret and of its sensors.
SimTurret implements it on the MuJoCo simulation; a real servo driver would implement the same."""

import math
import threading
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from robot_whisperer.ballistics import Point
from robot_whisperer.config import TurretConfig
from robot_whisperer.motion import SetpointGenerator
from robot_whisperer.world import ShotEvent, SimWorld, TargetInfo

Speed = Literal["slow", "normal", "fast"]
Limits = tuple[tuple[float, float], tuple[float, float]]


class EStopEngaged(RuntimeError):
    pass


@dataclass(frozen=True)
class TurretState:
    """Angles in radians, REP-103: pan positive to the left, tilt positive up."""

    pan: float
    tilt: float
    goal_pan: float
    goal_tilt: float
    moving: bool
    estop: bool


class ShotHandle:
    def __init__(self) -> None:
        self._resolved = threading.Event()
        self._event: ShotEvent | None = None

    def resolve(self, event: ShotEvent) -> None:
        self._event = event
        self._resolved.set()

    def wait(self, timeout: float) -> ShotEvent | None:
        self._resolved.wait(timeout)
        return self._event


class TurretDriver(Protocol):
    def limits(self) -> Limits: ...
    def move_to(self, pan: float, tilt: float, speed: Speed = "normal") -> None: ...
    def wait_until_settled(self, timeout: float) -> bool: ...
    def stop(self) -> None: ...
    def set_estop(self, engaged: bool) -> None: ...
    def fire(self) -> ShotHandle: ...
    def state(self) -> TurretState: ...


class Perception(Protocol):
    def targets(self) -> list[TargetInfo]: ...
    def pivot(self) -> Point: ...
    def barrel_length(self) -> float: ...


class SimTurret:
    """Thread-safe turret on the simulation. Other threads call the driver methods; the
    simulation thread calls tick(), which is the only place the world is touched."""

    def __init__(self, world: SimWorld, config: TurretConfig) -> None:
        self._world = world
        self._config = config
        self._limits = world.joint_limits()
        self._settle_tolerance = math.radians(config.settle_tolerance_deg)
        self._generator = SetpointGenerator(
            start=world.joint_positions(), max_acc=math.radians(config.max_acc_deg_s2)
        )
        self._changed = threading.Condition()
        self._fire_requests: list[ShotHandle] = []
        self._shots_in_flight: dict[int, ShotHandle] = {}
        self._reset_requested = False
        self._estop = False
        self._state = self._read_state()
        self._targets = world.targets()

    def limits(self) -> Limits:
        return self._limits

    def move_to(self, pan: float, tilt: float, speed: Speed = "normal") -> None:
        if not (math.isfinite(pan) and math.isfinite(tilt)):
            raise ValueError(f"pan and tilt must be finite, got {pan}, {tilt}")
        (pan_low, pan_high), (tilt_low, tilt_high) = self._limits
        goal = [min(max(pan, pan_low), pan_high), min(max(tilt, tilt_low), tilt_high)]
        with self._changed:
            if self._estop:
                raise EStopEngaged
            self._generator.set_goal(goal, max_vel=math.radians(self._config.speeds_deg_s[speed]))
            self._state = replace(self._state, goal_pan=goal[0], goal_tilt=goal[1], moving=True)

    def wait_until_settled(self, timeout: float) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: not self._state.moving, timeout)

    def stop(self) -> None:
        with self._changed:
            self._generator.stop()

    def set_estop(self, engaged: bool) -> None:
        with self._changed:
            self._estop = engaged
            if engaged:
                self._generator.stop()
                self._fire_requests.clear()
            self._state = replace(self._state, estop=engaged)

    def fire(self) -> ShotHandle:
        with self._changed:
            if self._estop:
                raise EStopEngaged
            handle = ShotHandle()
            self._fire_requests.append(handle)
            return handle

    def state(self) -> TurretState:
        with self._changed:
            return self._state

    def targets(self) -> list[TargetInfo]:
        with self._changed:
            return list(self._targets)

    def pivot(self) -> Point:
        return self._world.pivot.copy()

    def barrel_length(self) -> float:
        return self._world.barrel_length

    def reset_targets(self) -> None:
        with self._changed:
            self._reset_requested = True

    def tick(self) -> list[ShotEvent]:
        """Advance the simulation by one physics step. Simulation thread only."""
        with self._changed:
            if self._reset_requested:
                self._world.reset_targets()
                self._reset_requested = False
            for handle in self._fire_requests:
                self._shots_in_flight[self._world.fire()] = handle
            self._fire_requests.clear()
            pan, tilt = self._generator.step(self._world.dt)
        self._world.set_servo_targets(pan, tilt)
        events = self._world.step()
        with self._changed:
            for event in events:
                self._shots_in_flight.pop(event.shell).resolve(event)
            self._state = self._read_state()
            self._targets = self._world.targets()
            self._changed.notify_all()
        return events

    def _read_state(self) -> TurretState:
        pan, tilt = self._world.joint_positions()
        goal_pan, goal_tilt = self._generator.goal
        on_goal = abs(pan - goal_pan) < self._settle_tolerance and abs(tilt - goal_tilt) < (
            self._settle_tolerance
        )
        return TurretState(
            pan=pan,
            tilt=tilt,
            goal_pan=float(goal_pan),
            goal_tilt=float(goal_tilt),
            moving=not (self._generator.at_rest and on_goal),
            estop=self._estop,
        )
