import logging

import pytest
import rerun as rr

from robot_whisperer.agent import ToolOutcome, TurnResult
from robot_whisperer.driver import TurretState
from robot_whisperer.telemetry import Telemetry

STATE = TurretState(pan=-0.1, tilt=0.2, goal_pan=-0.1, goal_tilt=0.2, moving=False, estop=False)


def report_one_of_each(telemetry: Telemetry) -> None:
    telemetry.caption("go le")
    telemetry.heard("go left")
    telemetry.tool(ToolOutcome("aim_at_target", {"target": "red"}, True, "aimed at red", 0.1))
    telemetry.tool(ToolOutcome("fire", {}, False, "error: jammed", 0.0))
    telemetry.turn(TurnResult(heard="go left", reply="Firing."))
    telemetry.turret(STATE)
    telemetry.latency("llm_first_response", 0.5)
    telemetry.event("e-stop engaged", level="WARN")
    telemetry.say("Hit red.")


def test_terminal_log(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="robot_whisperer")
    report_one_of_each(Telemetry(rerun=False))
    assert "heard: go left" in caplog.text
    assert "tool: aim_at_target(target=red) -> aimed at red" in caplog.text
    assert "tool: fire() -> error: jammed" in caplog.text
    assert "reply: Firing." in caplog.text
    assert "! e-stop engaged" in caplog.text
    assert "turret: Hit red." in caplog.text


def test_rerun_recording() -> None:
    telemetry = Telemetry(rerun=True, spawn=False)
    recording = rr.memory_recording()
    report_one_of_each(telemetry)
    assert len(recording.drain_as_bytes()) > 0


def test_rerun_viewer_found_without_an_activated_venv(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from robot_whisperer.telemetry import rerun_viewer_path

    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    viewer = rerun_viewer_path()
    assert viewer is not None
    assert Path(viewer).is_file()
