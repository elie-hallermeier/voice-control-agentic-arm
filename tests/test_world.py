import math

import mujoco
import numpy as np
import pytest

from robot_whisperer.ballistics import aim_solution
from robot_whisperer.world import SHELL_COUNT, ShotEvent, SimWorld

TARGET_LAYOUT = {  # right_deg, distance_m, plate centre height_m
    "red": (30, 9, 1.3),
    "green": (-15, 12, 0.9),
    "blue": (-45, 8, 3.3),
    "yellow": (60, 14, 1.8),
}


@pytest.fixture
def world() -> SimWorld:
    return SimWorld()


def step_for(world: SimWorld, seconds: float) -> list[ShotEvent]:
    events = []
    for _ in range(round(seconds / world.dt)):
        events += world.step()
    return events


def step_until_shot_event(world: SimWorld) -> ShotEvent:
    for _ in range(round(4.0 / world.dt)):
        events = world.step()
        if events:
            return events[0]
    raise AssertionError("no shot event within 4 s")


def target(world: SimWorld, name: str) -> np.ndarray:
    return next(t.position for t in world.targets() if t.name == name)


def standing(world: SimWorld, name: str) -> bool:
    return next(t.standing for t in world.targets() if t.name == name)


def hold_turret_at(world: SimWorld, pan: float, tilt: float) -> None:
    world.data.joint("pan").qpos[0] = pan
    world.data.joint("tilt").qpos[0] = tilt
    world.set_servo_targets(pan, tilt)
    mujoco.mj_forward(world.model, world.data)


def test_model_names_and_limits(world: SimWorld) -> None:
    obj = mujoco.mjtObj
    names = [
        (obj.mjOBJ_JOINT, "pan"),
        (obj.mjOBJ_JOINT, "tilt"),
        (obj.mjOBJ_ACTUATOR, "pan_servo"),
        (obj.mjOBJ_ACTUATOR, "tilt_servo"),
        (obj.mjOBJ_SITE, "muzzle"),
        (obj.mjOBJ_CAMERA, "turret_cam"),
        (obj.mjOBJ_GEOM, "beacon"),
        (obj.mjOBJ_GEOM, "floor"),
    ]
    names += [(obj.mjOBJ_BODY, f"target_{color}") for color in TARGET_LAYOUT]
    names += [(obj.mjOBJ_GEOM, f"target_{color}_plate") for color in TARGET_LAYOUT]
    names += [(obj.mjOBJ_BODY, f"shell_{i}") for i in range(SHELL_COUNT)]
    for kind, name in names:
        assert mujoco.mj_name2id(world.model, kind, name) >= 0, name
    pan_range, tilt_range = world.joint_limits()
    assert pan_range == (-math.inf, math.inf)
    assert tilt_range == pytest.approx((math.radians(-10), math.radians(60)))
    assert world.pivot == pytest.approx([0, 0, 1.3])
    assert world.barrel_length == pytest.approx(1.16)


def test_targets_start_standing(world: SimWorld) -> None:
    step_for(world, 1.0)
    assert {t.name for t in world.targets()} == set(TARGET_LAYOUT)
    for name, (right_deg, distance, height) in TARGET_LAYOUT.items():
        bearing = math.radians(-right_deg)
        expected = [distance * math.cos(bearing), distance * math.sin(bearing), height]
        assert standing(world, name)
        assert target(world, name) == pytest.approx(expected, abs=0.05)


def test_servo_tracks_target(world: SimWorld) -> None:
    world.set_servo_targets(math.radians(-30), math.radians(10))
    step_for(world, 1.5)
    pan, tilt = world.joint_positions()
    assert math.degrees(pan) == pytest.approx(-30, abs=0.3)
    assert math.degrees(tilt) == pytest.approx(10, abs=0.3)


def test_idle_shells_stay_parked(world: SimWorld) -> None:
    step_for(world, 2.0)
    for i in range(SHELL_COUNT):
        assert world.data.body(f"shell_{i}").xpos == pytest.approx([-30, 2 * i, 40], abs=0.01)


def test_fire_spawns_at_muzzle(world: SimWorld) -> None:
    shell = world.fire()
    world.step()
    muzzle = world.data.site("muzzle").xpos
    assert np.linalg.norm(world.data.body(f"shell_{shell}").xpos - muzzle) < 0.1
    speed = np.linalg.norm(world.data.joint(f"shell_{shell}").qvel[:3])
    assert speed == pytest.approx(40, abs=0.5)


@pytest.mark.parametrize("name", list(TARGET_LAYOUT))
def test_shot_at_plate_registers_hit_and_topples(world: SimWorld, name: str) -> None:
    step_for(world, 0.5)
    solution = aim_solution(target(world, name), world.pivot, world.barrel_length, 40.0)
    assert solution is not None
    hold_turret_at(world, *solution)
    world.fire()
    assert step_until_shot_event(world).hit == name
    step_for(world, 3.0)
    assert not standing(world, name)


def test_physics_step_is_short_enough_to_stop_shells(world: SimWorld) -> None:
    # A shell must first touch a plate while its centre is still in the front half. A step that
    # lands it past the middle makes the contact push it out the back: a hit that moves nothing.
    plate_half_thickness = world.model.geom("target_red_plate").size[0]
    shell_radius = world.model.geom("shell_0").size[0]
    assert world.muzzle_speed * world.dt < plate_half_thickness + shell_radius


def test_reset_targets(world: SimWorld) -> None:
    step_for(world, 0.5)
    solution = aim_solution(target(world, "green"), world.pivot, world.barrel_length, 40.0)
    assert solution is not None
    hold_turret_at(world, *solution)
    world.fire()
    step_until_shot_event(world)
    step_for(world, 3.0)
    assert not standing(world, "green")
    world.reset_targets()
    step_for(world, 0.5)
    assert all(t.standing for t in world.targets())


def test_miss_reports_closest(world: SimWorld) -> None:
    step_for(world, 0.5)
    solution = aim_solution(target(world, "red"), world.pivot, world.barrel_length, 40.0)
    assert solution is not None
    pan, tilt = solution
    hold_turret_at(world, pan - math.radians(5), tilt)
    world.fire()
    event = step_until_shot_event(world)
    assert event.hit is None
    assert event.closest == "red"
    assert 0 < event.closest_distance < 3


def test_active_shells_are_reported_by_id(world: SimWorld) -> None:
    assert world.active_shells() == {}
    shell = world.fire()
    world.step()
    assert list(world.active_shells()) == [shell]


def test_firing_recoils_the_barrel_and_it_returns(world: SimWorld) -> None:
    step_for(world, 0.2)
    world.fire()
    deepest = 0.0
    for _ in range(round(0.15 / world.dt)):
        world.step()
        deepest = min(deepest, float(world.data.joint("recoil").qpos[0]))
    assert deepest < -0.03
    step_for(world, 0.6)
    assert abs(world.data.joint("recoil").qpos[0]) < 0.002


def test_muzzle_flash_shows_briefly(world: SimWorld) -> None:
    flash = world.model.geom("muzzle_flash").id
    light = world.model.light("muzzle_flash").id
    assert world.model.geom_rgba[flash][3] == 0
    world.fire()
    world.step()
    assert world.model.geom_rgba[flash][3] > 0
    assert world.model.light_active[light]
    step_for(world, 0.2)
    assert world.model.geom_rgba[flash][3] == 0
    assert not world.model.light_active[light]


def test_pan_turns_all_the_way_around(world: SimWorld) -> None:
    world.set_servo_targets(2 * math.pi + 0.5, 0.0)
    step_for(world, 4.0)
    assert world.joint_positions()[0] == pytest.approx(2 * math.pi + 0.5, abs=0.01)


def test_laser_stops_on_what_it_points_at(world: SimWorld) -> None:
    step_for(world, 0.5)
    red = target(world, "red")
    solution = aim_solution(red, world.pivot, world.barrel_length, 40.0)
    assert solution is not None
    hold_turret_at(world, *solution)
    start, end = world.laser()
    assert np.linalg.norm(start - world.data.site("muzzle").xpos) < 1e-6
    assert np.linalg.norm(end - red) < 0.4
    hold_turret_at(world, 0.0, math.radians(60))
    start, end = world.laser(max_range=40.0)
    assert np.linalg.norm(end - start) == pytest.approx(40.0)


def test_shots_fired_counts_each_shot(world: SimWorld) -> None:
    assert world.shots_fired == 0
    world.fire()
    world.fire()
    assert world.shots_fired == 2
