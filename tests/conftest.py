import threading
from collections.abc import Iterator

import pytest

from voice_turret.config import TurretConfig
from voice_turret.driver import SimTurret
from voice_turret.world import SimWorld


@pytest.fixture
def running_turret() -> Iterator[SimTurret]:
    """A turret whose simulation runs on a background thread as fast as it can."""
    turret = SimTurret(SimWorld(), TurretConfig())
    stopped = threading.Event()

    def simulate() -> None:
        while not stopped.is_set():
            turret.tick()

    thread = threading.Thread(target=simulate, daemon=True)
    thread.start()
    yield turret
    stopped.set()
    thread.join(timeout=5)
