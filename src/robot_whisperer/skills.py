"""The LLM's tools. On this side angles are degrees with right and up positive; below it the
driver speaks REP-103 radians (pan positive to the left)."""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from robot_whisperer.ballistics import aim_solution, line_of_sight
from robot_whisperer.config import TurretConfig
from robot_whisperer.driver import EStopEngaged, Perception, Speed, TurretDriver

MISS_REPORT_RADIUS_M = 3.0

TOOL_DESCRIPTIONS = {
    "move_by": (
        "Turn the turret relative to where it points now. right_deg: degrees to the right "
        "(negative = left). up_deg: degrees up (negative = down)."
    ),
    "move_to": (
        "Point the turret at absolute angles. right_deg: degrees right of straight ahead "
        "(negative = left). up_deg: degrees above level (negative = below). "
        "0, 0 is straight ahead and level."
    ),
    "aim_at_target": (
        "Aim at a named target. The turret computes the exact angles, including bullet drop. "
        "Use it before fire whenever the operator names a target."
    ),
    "fire": "Fire one shot where the turret points. Returns hit or miss.",
    "reset_targets": "Stand all knocked-down targets back up.",
}


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class TargetView:
    name: str
    right_deg: float
    up_deg: float
    distance_m: float
    standing: bool


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MoveArguments(_Arguments):
    right_deg: float
    up_deg: float
    speed: Literal["slow", "normal", "fast"] = "normal"


class AimArguments(_Arguments):
    target: str


class NoArguments(_Arguments):
    pass


class SkillsLike(Protocol):
    def tool_schemas(self) -> list[dict[str, Any]]: ...
    def state_line(self) -> str: ...
    def begin_turn(self) -> None: ...
    def execute(self, name: str, arguments: Mapping[str, Any]) -> str: ...


def format_angles(right_deg: float, up_deg: float, decimals: int = 0) -> str:
    """Pan reads as a heading within half a turn either way, however many turns it has made."""

    def side(value: float, positive: str, negative: str) -> str:
        value = round(value, decimals)
        return f"{positive if value >= 0 else negative} {abs(value):.{decimals}f}°"

    heading = round(right_deg, decimals) % 360
    if heading > 180:
        heading -= 360
    return f"{side(heading, 'right', 'left')}, {side(up_deg, 'up', 'down')}"


def nearest_turn(pan: float, current: float) -> float:
    """The same heading as `pan`, reached from `current` the shortest way around."""
    return current + math.remainder(pan - current, math.tau)


def format_state_line(
    right_deg: float, up_deg: float, estop: bool, targets: Sequence[TargetView]
) -> str:
    standing = ", ".join(
        f"{t.name} ({format_angles(t.right_deg, t.up_deg)}, {t.distance_m:.1f} m)"
        for t in targets
        if t.standing
    )
    down = ", ".join(target.name for target in targets if not target.standing)
    return (
        f"[state] aim {format_angles(right_deg, up_deg)} · e-stop {'ENGAGED' if estop else 'off'}"
        f" · standing: {standing or 'none'} · down: {down or 'none'}"
    )


TOOL_ARGUMENTS: dict[str, type[_Arguments]] = {
    "move_by": MoveArguments,
    "move_to": MoveArguments,
    "aim_at_target": AimArguments,
    "fire": NoArguments,
    "reset_targets": NoArguments,
}


def tool_schemas(target_names: Sequence[str]) -> list[dict[str, Any]]:
    schemas = []
    for name, arguments in TOOL_ARGUMENTS.items():
        parameters = arguments.model_json_schema()
        if name == "aim_at_target":
            parameters["properties"]["target"]["enum"] = list(target_names)
        function = {"name": name, "description": TOOL_DESCRIPTIONS[name], "parameters": parameters}
        schemas.append({"type": "function", "function": function})
    return schemas


def parse_arguments(name: str, arguments: Mapping[str, Any]) -> Any:
    """The tool's arguments checked against its schema; a ToolError the model can read otherwise."""
    if name not in TOOL_ARGUMENTS:
        raise ToolError(f"unknown tool '{name}'")
    try:
        return TOOL_ARGUMENTS[name].model_validate(arguments)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, problem['loc'])) or 'arguments'}: {problem['msg']}"
            for problem in error.errors()
        )
        raise ToolError(f"invalid arguments: {problems}") from None


class Skills:
    def __init__(
        self,
        turret: TurretDriver,
        perception: Perception,
        config: TurretConfig,
        reset_targets: Callable[[], None],
    ) -> None:
        self._turret = turret
        self._perception = perception
        self._config = config
        self._reset_targets = reset_targets
        self._target_names = [target.name for target in perception.targets()]
        self._shots_this_turn = 0
        self._last_shot_at = -math.inf
        self._handlers: dict[str, Callable[[Any], str]] = {
            "move_by": self._move_by,
            "move_to": self._move_to,
            "aim_at_target": self._aim_at_target,
            "fire": self._fire,
            "reset_targets": self._reset,
        }

    def tool_schemas(self) -> list[dict[str, Any]]:
        return tool_schemas(self._target_names)

    def state_line(self) -> str:
        state = self._turret.state()
        right_deg, up_deg = -math.degrees(state.pan), math.degrees(state.tilt)
        return format_state_line(right_deg, up_deg, state.estop, self._target_views())

    def begin_turn(self) -> None:
        self._shots_this_turn = 0

    def execute(self, name: str, arguments: Mapping[str, Any]) -> str:
        parsed = parse_arguments(name, arguments)
        try:
            return self._handlers[name](parsed)
        except EStopEngaged:
            raise ToolError("e-stop engaged; the operator must release it") from None

    def _move_by(self, arguments: MoveArguments) -> str:
        state = self._turret.state()
        pan = state.goal_pan - math.radians(arguments.right_deg)
        tilt = state.goal_tilt + math.radians(arguments.up_deg)
        return self._move(pan, tilt, arguments.speed)

    def _move_to(self, arguments: MoveArguments) -> str:
        pan = nearest_turn(-math.radians(arguments.right_deg), self._turret.state().goal_pan)
        return self._move(pan, math.radians(arguments.up_deg), arguments.speed)

    def _move(self, pan: float, tilt: float, speed: Speed) -> str:
        start = self._turret.state()
        self._turret.move_to(pan, tilt, speed)
        goal = self._turret.state()
        clamped = not (
            math.isclose(goal.goal_pan, pan, abs_tol=1e-9)
            and math.isclose(goal.goal_tilt, tilt, abs_tol=1e-9)
        )
        angle = max(abs(goal.goal_pan - start.pan), abs(goal.goal_tilt - start.tilt))
        travel_s = math.degrees(angle) / self._config.speeds_deg_s[speed]
        if not self._turret.wait_until_settled(travel_s + self._config.move_timeout_s):
            raise ToolError("turret did not settle in time")
        settled = self._turret.state()
        result = f"now at {format_angles(-math.degrees(settled.pan), math.degrees(settled.tilt))}"
        return f"{result} (clamped to limits)" if clamped else result

    def _aim_at_target(self, arguments: AimArguments) -> str:
        target = next((t for t in self._perception.targets() if t.name == arguments.target), None)
        if target is None:
            names = ", ".join(self._target_names)
            raise ToolError(f"unknown target '{arguments.target}' (targets: {names})")
        pivot = self._perception.pivot()
        solution = aim_solution(
            target.position, pivot, self._perception.barrel_length(), self._config.muzzle_speed
        )
        if solution is None:
            raise ToolError(f"{target.name} is out of range")
        pan, tilt = solution
        self._move(nearest_turn(pan, self._turret.state().goal_pan), tilt, "normal")
        angles = format_angles(-math.degrees(pan), math.degrees(tilt), decimals=1)
        distance = float(np.linalg.norm(target.position - pivot))
        result = f"aimed at {target.name}: {angles}, {distance:.1f} m"
        return result if target.standing else f"{result} ({target.name} is already down)"

    def _fire(self, _: NoArguments) -> str:
        limit = self._config.max_shots_per_turn
        if self._shots_this_turn >= limit:
            raise ToolError(f"shot limit reached ({limit} per command)")
        cooldown_left = self._config.fire_cooldown_s - (time.monotonic() - self._last_shot_at)
        if cooldown_left > 0:
            time.sleep(cooldown_left)
        if not self._turret.wait_until_settled(self._config.move_timeout_s):
            raise ToolError("turret did not settle in time")
        shot = self._turret.fire()
        self._shots_this_turn += 1
        self._last_shot_at = time.monotonic()
        event = shot.wait(self._config.shot_timeout_s + 1)
        if event is None:
            raise ToolError("the shot was cancelled")
        if event.hit:
            return f"hit {event.hit}"
        if event.closest and event.closest_distance < MISS_REPORT_RADIUS_M:
            return f"miss: passed {event.closest_distance:.1f} m from {event.closest}"
        return f"miss: nothing within {MISS_REPORT_RADIUS_M:.0f} m"

    def _reset(self, _: NoArguments) -> str:
        self._reset_targets()
        return "all targets standing"

    def _target_views(self) -> list[TargetView]:
        pivot = self._perception.pivot()
        views = []
        for target in self._perception.targets():
            pan, tilt = line_of_sight(target.position, pivot)
            distance = float(np.linalg.norm(target.position - pivot))
            views.append(
                TargetView(
                    target.name, -math.degrees(pan), math.degrees(tilt), distance, target.standing
                )
            )
        return views
