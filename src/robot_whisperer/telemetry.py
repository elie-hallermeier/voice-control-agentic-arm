"""Telemetry: the one place every stage reports to. Always logs to the terminal; optionally streams
to a Rerun viewer with time series of the turret and latencies next to a text log."""

import logging
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from robot_whisperer.agent import ToolOutcome, TurnResult, describe_call
from robot_whisperer.driver import TurretState

log = logging.getLogger("robot_whisperer")

LOG_LEVELS = {"INFO": logging.INFO, "WARN": logging.WARNING, "ERROR": logging.ERROR}


def rerun_viewer_path() -> str | None:
    """The Rerun viewer installed next to this Python, so it is found without an activated venv."""
    installed = Path(sys.executable).with_name("rerun")
    return str(installed) if installed.is_file() else shutil.which("rerun")


class Telemetry:
    def __init__(self, rerun: bool, *, spawn: bool = True) -> None:
        self._rerun: Any = None
        self._caption_showing = False
        if rerun:
            import rerun as rr
            import rerun.blueprint as rrb

            rr.init("robot_whisperer")
            if spawn:
                try:
                    rr.spawn(executable_path=rerun_viewer_path())
                except RuntimeError as error:
                    log.warning("Rerun dashboard unavailable, continuing without it: %s", error)
                    return
            rr.send_blueprint(
                rrb.Blueprint(
                    rrb.Horizontal(
                        rrb.Vertical(
                            rrb.TimeSeriesView(origin="/turret", name="Turret angles (deg)"),
                            rrb.TimeSeriesView(origin="/latency", name="Latency (ms)"),
                        ),
                        rrb.TextLogView(origin="/log", name="What happened"),
                    )
                )
            )
            self._rerun = rr

    def caption(self, text: str) -> None:
        """What the microphone is hearing right now, rewritten as the speech model revises it."""
        if sys.stdout.isatty():
            print(f"\r  … {text[:90]:<90}", end="", flush=True)
            self._caption_showing = True

    def heard(self, text: str) -> None:
        self._log(f"heard: {text}")

    def tool(self, outcome: ToolOutcome) -> None:
        line = f"tool: {describe_call(outcome.name, outcome.arguments)} -> {outcome.text}"
        self._log(line, "INFO" if outcome.ok else "WARN")

    def turn(self, result: TurnResult) -> None:
        if result.reply:
            self._log(f"reply: {result.reply}")
        if result.leaked_tool_call:
            self._log("the model wrote a tool call as text instead of calling it", "WARN")

    def say(self, text: str) -> None:
        self._log(f"turret: {text}")

    def event(self, text: str, level: str = "INFO") -> None:
        self._log(f"! {text}", level)

    def turret(self, state: TurretState) -> None:
        if self._rerun is None:
            return
        rr = self._rerun
        rr.set_time("wall", timestamp=time.time())
        rr.log("turret/right_deg/actual", rr.Scalars(-math.degrees(state.pan)))
        rr.log("turret/right_deg/goal", rr.Scalars(-math.degrees(state.goal_pan)))
        rr.log("turret/up_deg/actual", rr.Scalars(math.degrees(state.tilt)))
        rr.log("turret/up_deg/goal", rr.Scalars(math.degrees(state.goal_tilt)))

    def latency(self, stage: str, seconds: float) -> None:
        log.debug("latency %s: %.0f ms", stage, seconds * 1000)
        if self._rerun is not None:
            self._rerun.set_time("wall", timestamp=time.time())
            self._rerun.log(f"latency/{stage}_ms", self._rerun.Scalars(seconds * 1000))

    def _log(self, text: str, level: str = "INFO") -> None:
        if self._caption_showing:
            print("\r" + " " * 96 + "\r", end="", flush=True)
            self._caption_showing = False
        log.log(LOG_LEVELS[level], text)
        if self._rerun is not None:
            self._rerun.set_time("wall", timestamp=time.time())
            self._rerun.log("log", self._rerun.TextLog(text, level=level))
