import numpy as np

from robot_whisperer.motion import SetpointGenerator

DT = 0.002
MAX_ACC = 6.0
MAX_VEL = 1.5


def run_until_rest(generator: SetpointGenerator, max_seconds: float = 10.0) -> list[np.ndarray]:
    velocities = []
    for _ in range(int(max_seconds / DT)):
        generator.step(DT)
        velocities.append(generator.velocity)
        if generator.at_rest:
            break
    return velocities


def assert_smooth(velocities: list[np.ndarray], start_velocity: np.ndarray) -> None:
    previous = start_velocity
    for velocity in velocities:
        assert np.all(np.abs(velocity) <= MAX_VEL + 1e-9)
        assert np.all(np.abs(velocity - previous) <= MAX_ACC * DT + 1e-9)
        previous = velocity


def test_reaches_goal_from_rest() -> None:
    generator = SetpointGenerator(start=[0.0, 0.0], max_acc=MAX_ACC)
    generator.set_goal([1.0, -0.5], max_vel=MAX_VEL)
    run_until_rest(generator)
    assert generator.at_rest
    assert np.array_equal(generator.position, [1.0, -0.5])


def test_respects_limits() -> None:
    generator = SetpointGenerator(start=[0.0, 0.0], max_acc=MAX_ACC)
    generator.set_goal([2.0, 0.7], max_vel=MAX_VEL)
    assert_smooth(run_until_rest(generator), start_velocity=np.zeros(2))


def test_coordinated_arrival() -> None:
    generator = SetpointGenerator(start=[0.0, 0.0], max_acc=MAX_ACC)
    generator.set_goal([1.0, 0.2], max_vel=MAX_VEL)
    arrival_step = [-1, -1]
    for step in range(int(10 / DT)):
        generator.step(DT)
        for axis in range(2):
            arrived = generator.position[axis] == generator.goal[axis]
            if arrival_step[axis] < 0 and arrived and generator.velocity[axis] == 0:
                arrival_step[axis] = step
        if generator.at_rest:
            break
    assert min(arrival_step) >= 0
    assert abs(arrival_step[0] - arrival_step[1]) <= 2


def test_retarget_mid_motion_is_smooth() -> None:
    generator = SetpointGenerator(start=[0.0, 0.0], max_acc=MAX_ACC)
    generator.set_goal([2.0, 1.0], max_vel=MAX_VEL)
    for _ in range(300):
        generator.step(DT)
    assert not generator.at_rest
    velocity_before = generator.velocity
    generator.set_goal([-1.0, 1.5], max_vel=MAX_VEL)
    assert_smooth(run_until_rest(generator), start_velocity=velocity_before)
    assert np.array_equal(generator.position, [-1.0, 1.5])


def test_stop_decelerates_to_rest() -> None:
    generator = SetpointGenerator(start=[0.0, 0.0], max_acc=MAX_ACC)
    generator.set_goal([3.0, 0.0], max_vel=MAX_VEL)
    while abs(generator.velocity[0]) < MAX_VEL:
        generator.step(DT)
    speed = abs(generator.velocity[0])
    generator.stop()
    velocities = run_until_rest(generator)
    assert generator.at_rest
    assert len(velocities) * DT <= speed / MAX_ACC + 0.01
    assert_smooth(velocities, start_velocity=np.array([speed, 0.0]))
    assert generator.position[0] < 3.0


def test_goal_equal_to_position_is_at_rest() -> None:
    generator = SetpointGenerator(start=[0.3, -0.2], max_acc=MAX_ACC)
    generator.set_goal([0.3, -0.2], max_vel=MAX_VEL)
    generator.step(DT)
    assert generator.at_rest
