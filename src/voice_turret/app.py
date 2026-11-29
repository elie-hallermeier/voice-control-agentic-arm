"""Wires everything together. The simulation and viewer run on this thread, the brain on its own
thread, and speech (or typed commands) feeds the brain through the utterance queue."""

import logging
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from itertools import pairwise
from typing import Any, Protocol, TextIO

import mujoco
import numpy as np

from voice_turret.agent import Agent, ChatClient, ToolOutcome, describe_call
from voice_turret.ballistics import Point
from voice_turret.config import Config
from voice_turret.driver import SimTurret, TurretDriver
from voice_turret.skills import Skills
from voice_turret.speech import Ears, SpeechUnavailable, UtteranceQueue, read_text_commands
from voice_turret.telemetry import Telemetry
from voice_turret.world import SimWorld

log = logging.getLogger("voice_turret")

KEYS = {"estop": 32, "mute": ord("8"), "reset_targets": ord("9")}  # Space, 8, 9 (GLFW codes)
KEY_LEGEND = ("Space\n8\n9", "e-stop (press again to release)\nmute microphone\nreset targets")
FRAME_SECONDS = 1 / 60
MAX_STEPS_PER_FRAME = 50
TELEMETRY_PERIOD_S = 1 / 30
TRAIL_LENGTH = 12
BEACON_COLORS = {
    "LISTENING": (0.2, 0.9, 0.3, 1.0),
    "THINKING": (1.0, 0.7, 0.1, 1.0),
    "MUTED": (0.5, 0.5, 0.5, 1.0),
    "E-STOP": (1.0, 0.1, 0.1, 1.0),
}


class ModelLister(Protocol):
    def list(self) -> Any: ...


def check_ollama(client: ModelLister, model: str) -> str | None:
    """None when Ollama is up and has the model, else a one-line fix for the operator."""
    try:
        pulled = [entry.model for entry in client.list().models]
    except ConnectionError:
        return "Ollama is not running. Start it with: ollama serve"
    if (model if ":" in model else f"{model}:latest") not in pulled:
        return f"Model {model} is not pulled. Run: ollama pull {model}"
    return None


def hud_text(text: str) -> str:
    """MuJoCo's overlay font only has ASCII."""
    return text.replace("°", " deg").replace("→", "->").replace("…", "...")


def make_key_handler(
    turret: TurretDriver,
    halt: Callable[[], None],
    toggle_mute: Callable[[], bool] | None,
    telemetry: Telemetry,
    reset_targets: Callable[[], None] = lambda: None,
) -> Callable[[int], None]:
    def on_key(key: int) -> None:
        if key == KEYS["estop"]:
            engaged = not turret.state().estop
            turret.set_estop(engaged)
            if engaged:
                halt()
            telemetry.event(
                "e-stop ENGAGED" if engaged else "e-stop released", "WARN" if engaged else "INFO"
            )
        elif key == KEYS["mute"] and toggle_mute is not None:
            telemetry.event("microphone muted" if toggle_mute() else "microphone on")
        elif key == KEYS["reset_targets"]:
            reset_targets()
            telemetry.event("targets reset")

    return on_key


def run(
    config: Config,
    *,
    text_mode: bool,
    headless: bool = False,
    client: ChatClient | None = None,
    stdin: TextIO | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    if client is None:
        import ollama

        real_client = ollama.Client(host=config.agent.host, timeout=config.agent.request_timeout_s)
        problem = check_ollama(real_client, config.agent.model)
        if problem:
            log.error(problem)
            return 1
        client = real_client
    app = _App(config, client, stop_event or threading.Event())
    return app.run(text_mode=text_mode, headless=headless, stdin=stdin or sys.stdin)


class _App:
    def __init__(self, config: Config, client: ChatClient, stopped: threading.Event) -> None:
        self.config = config
        self.stopped = stopped
        self.telemetry = Telemetry(config.rerun)
        self.world = SimWorld(
            muzzle_speed=config.turret.muzzle_speed, shot_timeout=config.turret.shot_timeout_s
        )
        self.turret = SimTurret(self.world, config.turret)
        self.skills = Skills(self.turret, self.turret, config.turret, self.turret.reset_targets)
        self.queue = UtteranceQueue()
        self.agent = Agent(
            client, self.skills, config.agent, pending=self.queue.has_pending, on_tool=self._on_tool
        )
        self.ears: Ears | None = None
        self.muted = False
        self.heard = ""
        self.last_action = ""
        self.trails: dict[int, deque[Point]] = {}

    def run(self, text_mode: bool, headless: bool, stdin: TextIO) -> int:
        model = self.config.agent.model
        self.telemetry.event(f"loading {model}")
        try:
            self.telemetry.event(f"model ready in {self.agent.warm_up():.1f} s")
        except Exception as error:  # Ollama, network and model errors end the run with one line
            log.error(f"Could not load the model {model}: {error}")
            return 1
        if self.stopped.is_set():
            return 0
        threading.Thread(target=self._think, name="brain", daemon=True).start()
        if text_mode:
            threading.Thread(target=self._read_typed_commands, args=(stdin,), daemon=True).start()
            self.telemetry.event("listening (type a command and press Enter)")
        else:
            self.ears = Ears(self.config.speech, self.queue, self._halt, self._on_caption)
            try:
                self.ears.start()
            except SpeechUnavailable as error:
                log.error(str(error))
                return 1
            if self.stopped.is_set():
                self.ears.close()
                return 0
            self.telemetry.event("listening (speak to the turret)")
        try:
            if headless:
                self._simulate(viewer=None)
            else:
                self._run_viewer()
        except KeyboardInterrupt:
            pass
        finally:
            self.stopped.set()
            self.agent.abort()
            self.turret.stop()
            if self.ears is not None:
                self.ears.close()
        return 0

    def _run_viewer(self) -> None:
        import mujoco.viewer

        toggle_mute = self._toggle_mute if self.ears is not None else None
        on_key = make_key_handler(
            self.turret, self._halt, toggle_mute, self.telemetry, self.turret.reset_targets
        )
        with mujoco.viewer.launch_passive(
            self.world.model,
            self.world.data,
            key_callback=on_key,
            show_left_ui=False,
            show_right_ui=False,
        ) as viewer:
            self._simulate(viewer)

    def _simulate(self, viewer: Any) -> None:
        """Step physics in real time; draw at about 60 frames a second."""
        wall_start, sim_start = time.perf_counter(), self.world.data.time
        next_telemetry = sim_start
        while not self.stopped.is_set() and (viewer is None or viewer.is_running()):
            frame_start = time.perf_counter()
            behind = (frame_start - wall_start) - (self.world.data.time - sim_start)
            steps = min(MAX_STEPS_PER_FRAME, int(behind / self.world.dt))
            for _ in range(max(steps, 0)):
                self.turret.tick()
            if steps >= MAX_STEPS_PER_FRAME:
                wall_start, sim_start = frame_start, self.world.data.time
            if self.world.data.time >= next_telemetry:
                self.telemetry.turret(self.turret.state())
                next_telemetry = self.world.data.time + TELEMETRY_PERIOD_S
            if viewer is not None:
                self._draw(viewer)
            time.sleep(max(0.0, FRAME_SECONDS - (time.perf_counter() - frame_start)))

    def _draw(self, viewer: Any) -> None:
        status = self._status()
        with viewer.lock():
            self.world.model.geom_rgba[self.world.model.geom("beacon").id] = BEACON_COLORS[status]
            self._draw_trails(viewer.user_scn)
        # set_texts takes the viewer lock itself, so it must run outside the block above.
        viewer.set_texts(
            [
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    "Status\nHeard\nLast action",
                    hud_text(f"{status}\n{self.heard}\n{self.last_action}"),
                ),
                (
                    mujoco.mjtFontScale.mjFONTSCALE_100,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    *KEY_LEGEND,
                ),
            ]
        )
        viewer.sync()

    def _draw_trails(self, scene: Any) -> None:
        shells = self.world.active_shells()
        for shell in list(self.trails):
            if shell not in shells:
                del self.trails[shell]
        for shell, position in shells.items():
            self.trails.setdefault(shell, deque(maxlen=TRAIL_LENGTH)).append(position)
        scene.ngeom = 0
        for trail in self.trails.values():
            for start, end in pairwise(trail):
                if scene.ngeom >= scene.maxgeom:
                    return
                geom = scene.geoms[scene.ngeom]
                color = np.array([1.0, 0.6, 0.1, 0.8], dtype=np.float32)
                mujoco.mjv_initGeom(
                    geom,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    np.zeros(3),
                    np.zeros(3),
                    np.eye(3).ravel(),
                    color,
                )
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, start, end)
                scene.ngeom += 1

    def _status(self) -> str:
        if self.turret.state().estop:
            return "E-STOP"
        if self.muted:
            return "MUTED"
        return "THINKING" if self.queue.busy() else "LISTENING"

    def _think(self) -> None:
        while not self.stopped.is_set():
            utterance = self.queue.get_batch(timeout=0.2)
            if utterance is None:
                continue
            self.heard = utterance.text
            self.telemetry.heard(utterance.text)
            self.skills.begin_turn()
            try:
                result = self.agent.handle(utterance.text)
            except Exception as error:  # a model or network failure must not stop the brain
                self.telemetry.event(f"brain error: {error}", "ERROR")
                continue
            finally:
                self.queue.task_done()
            self.telemetry.turn(result)
            self.telemetry.latency("speech_to_text", utterance.heard_at - utterance.ended_at)
            if result.llm_seconds:
                self.telemetry.latency("llm_first_response", result.llm_seconds[0])
            if result.first_action_at is not None:
                self.telemetry.latency(
                    "heard_to_motion", result.first_action_at - utterance.ended_at
                )
            self.telemetry.latency("turn_total", time.perf_counter() - utterance.ended_at)

    def _read_typed_commands(self, stdin: TextIO) -> None:
        read_text_commands(self.queue, self._halt, self.stopped, stdin)
        self.queue.wait_until_idle()
        self.stopped.set()

    def _halt(self) -> None:
        self.turret.stop()
        self.agent.abort()
        self.queue.clear()
        self.telemetry.event("stop")

    def _toggle_mute(self) -> bool:
        assert self.ears is not None
        self.muted = self.ears.toggle_mute()
        return self.muted

    def _on_caption(self, text: str) -> None:
        self.heard = f"{text} …"
        self.telemetry.caption(text)

    def _on_tool(self, outcome: ToolOutcome) -> None:
        self.last_action = f"{describe_call(outcome.name, outcome.arguments)} → {outcome.text}"
        self.telemetry.tool(outcome)
