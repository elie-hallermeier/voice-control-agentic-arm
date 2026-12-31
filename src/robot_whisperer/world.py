"""The MuJoCo test range: turret servos, a pool of shells, and four targets.
Not thread-safe: only the simulation thread may call it."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from robot_whisperer.ballistics import Point

SCENE_XML = Path(__file__).with_name("scene.xml")
SHELL_COUNT = 8
SHELL_LINGER_S = 1.5
MUZZLE_FLASH_S = 0.05
UPRIGHT_MIN = math.cos(math.radians(45))


@dataclass(frozen=True)
class TargetInfo:
    name: str
    position: Point
    standing: bool


@dataclass(frozen=True)
class ShotEvent:
    shell: int
    hit: str | None
    closest: str | None
    closest_distance: float
    landing: Point | None


@dataclass
class _Flight:
    fired_at: float
    closest_distance: dict[str, float] = field(default_factory=dict)
    resolved_at: float | None = None


class SimWorld:
    TARGETS = ("red", "green", "blue", "yellow")

    def __init__(
        self, xml_path: Path = SCENE_XML, muzzle_speed: float = 40.0, shot_timeout: float = 3.0
    ) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.muzzle_speed = muzzle_speed
        self.shot_timeout = shot_timeout

        model = self.model
        self._pan_joint = model.joint("pan")
        self._tilt_joint = model.joint("tilt")
        self._pan_actuator = model.actuator("pan_servo").id
        self._tilt_actuator = model.actuator("tilt_servo").id
        self._muzzle_site = model.site("muzzle").id
        self._tilt_body = model.body("tilt_link").id
        self._plate_bodies = {name: model.body(f"target_{name}").id for name in self.TARGETS}
        self._plate_joints = {name: model.joint(f"target_{name}") for name in self.TARGETS}
        self._target_by_geom = {
            model.geom(f"target_{name}_plate").id: name for name in self.TARGETS
        }
        self._ground_geoms = {model.geom("floor").id} | {
            model.geom(f"pedestal_{name}").id for name in self.TARGETS
        }
        self._shell_joints = [model.joint(f"shell_{i}") for i in range(SHELL_COUNT)]
        self._shell_bodies = [model.body(f"shell_{i}").id for i in range(SHELL_COUNT)]
        self._shell_by_geom = {model.geom(f"shell_{i}").id: i for i in range(SHELL_COUNT)}
        self._parking = [
            model.qpos0[j.qposadr[0] : j.qposadr[0] + 7].copy() for j in self._shell_joints
        ]
        self._flights: dict[int, _Flight] = {}
        self._recoil_velocity = model.joint("recoil").dofadr[0]
        # Momentum conservation: the barrel recoils with the shell's momentum.
        shell_momentum = model.body("shell_0").mass[0] * muzzle_speed
        self._recoil_speed = shell_momentum / model.body("barrel").mass[0]
        self._flash_geoms = [
            g for g in range(model.ngeom) if model.geom(g).name.startswith("muzzle_flash")
        ]
        self._flash_alpha = model.geom_rgba[self._flash_geoms, 3].copy()
        model.geom_rgba[self._flash_geoms, 3] = 0.0
        self._flash_light = model.light("muzzle_flash").id
        self._flash_until = -math.inf
        self.shots_fired = 0

        mujoco.mj_forward(model, self.data)
        self.pivot: Point = self.data.joint("tilt").xanchor.copy()
        self.barrel_length = float(
            np.linalg.norm(self.data.site_xpos[self._muzzle_site] - self.pivot)
        )

    def joint_limits(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Each joint's (low, high) in radians; a joint without limits gives (-inf, inf)."""

        def limits(joint: Any) -> tuple[float, float]:
            if not self.model.jnt_limited[joint.id]:
                return -math.inf, math.inf
            low, high = joint.range
            return float(low), float(high)

        return limits(self._pan_joint), limits(self._tilt_joint)

    def joint_positions(self) -> tuple[float, float]:
        qpos = self.data.qpos
        return float(qpos[self._pan_joint.qposadr[0]]), float(qpos[self._tilt_joint.qposadr[0]])

    def joint_velocities(self) -> tuple[float, float]:
        qvel = self.data.qvel
        return float(qvel[self._pan_joint.dofadr[0]]), float(qvel[self._tilt_joint.dofadr[0]])

    def set_servo_targets(self, pan: float, tilt: float) -> None:
        self.data.ctrl[self._pan_actuator] = pan
        self.data.ctrl[self._tilt_actuator] = tilt

    def fire(self) -> int:
        """Launch a shell from the muzzle along the barrel and return its index."""
        shell = self._free_shell()
        joint = self._shell_joints[shell]
        position = joint.qposadr[0]
        velocity = joint.dofadr[0]
        direction = self.data.site_xmat[self._muzzle_site].reshape(3, 3)[:, 0]
        self.data.qpos[position : position + 3] = self.data.site_xpos[self._muzzle_site]
        self.data.qpos[position + 3 : position + 7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qvel[velocity : velocity + 6] = 0.0
        self.data.qvel[velocity : velocity + 3] = direction * self.muzzle_speed
        self.data.qvel[self._recoil_velocity] = -self._recoil_speed
        self._flash_until = self.data.time + MUZZLE_FLASH_S
        self.shots_fired += 1
        self._flights[shell] = _Flight(fired_at=self.data.time)
        return shell

    def step(self) -> list[ShotEvent]:
        self._park_idle_shells()
        mujoco.mj_step(self.model, self.data)
        flashing = self.data.time < self._flash_until
        self.model.geom_rgba[self._flash_geoms, 3] = self._flash_alpha if flashing else 0.0
        self.model.light_active[self._flash_light] = flashing
        return self._track_flights()

    def targets(self) -> list[TargetInfo]:
        return [
            TargetInfo(
                name=name, position=self.data.xpos[body].copy(), standing=self._is_upright(body)
            )
            for name, body in self._plate_bodies.items()
        ]

    def reset_targets(self) -> None:
        for joint in self._plate_joints.values():
            position, velocity = joint.qposadr[0], joint.dofadr[0]
            self.data.qpos[position : position + 7] = self.model.qpos0[position : position + 7]
            self.data.qvel[velocity : velocity + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def active_shells(self) -> dict[int, Point]:
        return {shell: self.data.xpos[self._shell_bodies[shell]].copy() for shell in self._flights}

    def laser(self, max_range: float = 40.0) -> tuple[Point, Point]:
        """The aiming laser: from the muzzle along the barrel to the first thing it hits."""
        start = self.data.site_xpos[self._muzzle_site].copy()
        direction = self.data.site_xmat[self._muzzle_site].reshape(3, 3)[:, 0].copy()
        hit_geom = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(
            self.model, self.data, start, direction, None, 1, self._tilt_body, hit_geom
        )
        reach = distance if 0 <= distance < max_range else max_range
        return start, start + direction * reach

    def _is_upright(self, body: int) -> bool:
        return bool(self.data.xmat[body][8] > UPRIGHT_MIN)

    def _free_shell(self) -> int:
        idle = [shell for shell in range(SHELL_COUNT) if shell not in self._flights]
        if idle:
            return idle[0]
        landed = [
            shell for shell, flight in self._flights.items() if flight.resolved_at is not None
        ]
        if not landed:
            raise RuntimeError("every shell is still in flight")
        oldest = min(landed, key=lambda shell: self._flights[shell].fired_at)
        del self._flights[oldest]
        return oldest

    def _park_idle_shells(self) -> None:
        for shell, joint in enumerate(self._shell_joints):
            if shell not in self._flights:
                self.data.qpos[joint.qposadr[0] : joint.qposadr[0] + 7] = self._parking[shell]
                self.data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] = 0.0

    def _first_contacts(self) -> dict[int, int]:
        """Map each shell touching something to the geom it touches."""
        touching: dict[int, int] = {}
        count = self.data.ncon
        contacts = self.data.contact
        for geom1, geom2 in zip(contacts.geom1[:count], contacts.geom2[:count], strict=True):
            for shell_geom, other in ((geom1, geom2), (geom2, geom1)):
                shell = self._shell_by_geom.get(int(shell_geom))
                if shell is not None and int(other) not in self._shell_by_geom:
                    touching.setdefault(shell, int(other))
        return touching

    def _track_flights(self) -> list[ShotEvent]:
        now = self.data.time
        touching = self._first_contacts()
        standing_targets = {
            name: self.data.xpos[body]
            for name, body in self._plate_bodies.items()
            if self._is_upright(body)
        }
        events = []
        for shell, flight in list(self._flights.items()):
            if flight.resolved_at is not None:
                if now - flight.resolved_at > SHELL_LINGER_S:
                    del self._flights[shell]
                continue
            position = self.data.xpos[self._shell_bodies[shell]]
            for name, centre in standing_targets.items():
                distance = float(np.linalg.norm(position - centre))
                flight.closest_distance[name] = min(
                    distance, flight.closest_distance.get(name, math.inf)
                )
            other = touching.get(shell)
            if other in self._target_by_geom:
                events.append(
                    self._resolve(shell, flight, hit=self._target_by_geom[other], landing=None)
                )
            elif other in self._ground_geoms:
                events.append(self._resolve(shell, flight, hit=None, landing=position.copy()))
            elif now - flight.fired_at > self.shot_timeout:
                events.append(self._resolve(shell, flight, hit=None, landing=None))
        return events

    def _resolve(
        self, shell: int, flight: _Flight, hit: str | None, landing: Point | None
    ) -> ShotEvent:
        flight.resolved_at = self.data.time
        closest = min(
            flight.closest_distance, key=flight.closest_distance.__getitem__, default=None
        )
        closest_distance = flight.closest_distance[closest] if closest else math.inf
        return ShotEvent(shell, hit, closest, closest_distance, landing)
