"""Wires everything together. The simulation and viewer run on this thread, the brain on its own
thread, and speech (or typed commands) feeds the brain through the utterance queue."""

import logging
import math
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from itertools import pairwise
from typing import Any, Protocol, TextIO

import mujoco
import numpy as np

from robot_whisperer.agent import Agent, ChatClient, ToolOutcome, describe_call
from robot_whisperer.ballistics import Point
from robot_whisperer.config import Config
from robot_whisperer.driver import SimTurret, TurretDriver
from robot_whisperer.narration import outcome, readback
from robot_whisperer.skills import Skills
from robot_whisperer.sound import SoundEffects
from robot_whisperer.speech import (
    Ears,
    SpeechUnavailable,
    UtteranceQueue,
    read_text_commands,
    split_stop,
)
from robot_whisperer.telemetry import Telemetry
from robot_whisperer.voice import Voice
from robot_whisperer.world import ShotEvent, SimWorld

log = logging.getLogger("robot_whisperer")

KEYS = {"estop": 32, "mute": ord("8"), "reset_targets": ord("9")}  # Space, 8, 9 (GLFW codes)
KEY_LEGEND = ("Space\n8\n9", "e-stop (press again to release)\nmute microphone\nreset targets")
FRAME_SECONDS = 1 / 60
MAX_STEPS_PER_FRAME = 100  # 0.1 s of simulation
TELEMETRY_PERIOD_S = 1 / 30
TRAIL_LENGTH = 12
TRACER_COLOR = np.array([1.0, 0.6, 0.1, 0.8], dtype=np.float32)
LASER_COLOR = np.array([0.85, 0.08, 0.08, 0.5], dtype=np.float32)
LASER_GLOW = 0.2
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
        self.sound = SoundEffects(config.sound)
        self.voice = Voice(config.voice)
        self.shots_heard = 0
        self.world = SimWorld(
            muzzle_speed=config.turret.muzzle_speed, shot_timeout=config.turret.shot_timeout_s
        )
        self.turret = SimTurret(self.world, config.turret)
        self.skills = Skills(self.turret, self.turret, config.turret, self.turret.reset_targets)
        self.queue = UtteranceQueue()
        self.agent = Agent(
            client,
            self.skills,
            config.agent,
            pending=self.queue.has_pending,
            on_tool=self._on_tool,
            on_plan=self._on_plan,
        )
        self.ears: Ears | None = None
        self.muted = False
        self.heard = ""
        self.last_action = ""
        self.turret_says = ""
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
            self.ears = Ears(
                self.config.speech,
                self.queue,
                self._halt,
                self._on_caption,
                heard_while_speaking=self.voice.heard_while_speaking,
            )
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
            self.sound.close()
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
            events = []
            for _ in range(max(steps, 0)):
                events += self.turret.tick()
            self._play_sounds(events)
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
            self._draw_laser_and_trails(viewer.user_scn)
        # set_texts takes the viewer lock itself, so it must run outside the block above.
        viewer.set_texts(
            [
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    "Status\nHeard\nTurret says\nLast action",
                    hud_text(f"{status}\n{self.heard}\n{self.turret_says}\n{self.last_action}"),
                ),
                (
                    mujoco.mjtFontScale.mjFONTSCALE_100,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    *KEY_LEGEND,
                ),
            ]
        )
        viewer.sync()

    def _draw_laser_and_trails(self, scene: Any) -> None:
        """Extra geoms drawn on top of the model: the aiming laser and the shells' tracer trails."""
        scene.ngeom = 0
        start, end = self.world.laser()
        _add_geom(scene, mujoco.mjtGeom.mjGEOM_LINE, LASER_COLOR, start, end, 2, LASER_GLOW)
        _add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, LASER_COLOR, end, end, 0.025, LASER_GLOW)
        shells = self.world.active_shells()
        for shell in list(self.trails):
            if shell not in shells:
                del self.trails[shell]
        for shell, position in shells.items():
            self.trails.setdefault(shell, deque(maxlen=TRAIL_LENGTH)).append(position)
        for trail in self.trails.values():
            for start, end in pairwise(trail):
                _add_geom(
                    scene, mujoco.mjtGeom.mjGEOM_CAPSULE, TRACER_COLOR, start, end, width=0.012
                )

    def _play_sounds(self, events: list[ShotEvent]) -> None:
        """Gunshot for each new shot, steel ring for each hit, motor whine at the turret's speed."""
        if self.world.shots_fired > self.shots_heard:
            self.shots_heard = self.world.shots_fired
            self.sound.shot()
        for event in events:
            if event.hit:
                self.sound.hit()
        pan_speed, tilt_speed = self.world.joint_velocities()
        self.sound.motor(math.hypot(pan_speed, tilt_speed))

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
                self.telemetry.turn(result)
                said = outcome(result)
                if said:
                    self._speak(said)
                self.telemetry.latency("speech_to_text", utterance.heard_at - utterance.ended_at)
                if result.llm_seconds:
                    self.telemetry.latency("llm_first_response", result.llm_seconds[0])
                if result.first_action_at is not None:
                    self.telemetry.latency(
                        "heard_to_motion", result.first_action_at - utterance.ended_at
                    )
                self.telemetry.latency("turn_total", time.perf_counter() - utterance.ended_at)
            except Exception as error:  # a model or network failure must not stop the brain
                self.telemetry.event(f"brain error: {error}", "ERROR")
            finally:
                self.queue.task_done()

    def _read_typed_commands(self, stdin: TextIO) -> None:
        read_text_commands(self.queue, self._halt, self.stopped, stdin)
        self.queue.wait_until_idle()
        self.stopped.set()

    def _halt(self) -> None:
        self.turret.stop()
        self.agent.abort()
        self.queue.clear()
        self.telemetry.event("stop")
        self._speak("Holding position.")

    def _toggle_mute(self) -> bool:
        assert self.ears is not None
        self.muted = self.ears.toggle_mute()
        return self.muted

    def _on_caption(self, text: str) -> None:
        self.heard = f"{text} …"
        self.telemetry.caption(text)

    def _on_plan(self, calls: list[tuple[str, dict[str, Any]]]) -> None:
        self._speak(readback(calls))

    def _speak(self, text: str) -> None:
        """Tell the operator something: out loud, in the terminal, and in the viewer overlay."""
        self.turret_says = text
        self.telemetry.say(text)
        if not split_stop(text)[0]:  # the microphone would take the turret saying "stop" for yours
            self.voice.say(text)

    def _on_tool(self, outcome: ToolOutcome) -> None:
        self.last_action = f"{describe_call(outcome.name, outcome.arguments)} → {outcome.text}"
        self.telemetry.tool(outcome)


def _add_geom(
    scene: Any,
    geom_type: int,
    color: Any,
    start: Point,
    end: Point,
    width: float,
    glow: float = 0.6,
) -> None:
    """Append a glowing geom to the viewer's scene: a sphere at `end`, or a line/capsule from
    `start` to `end`. Silently skipped when the scene is full."""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    size = np.array([width, 0.0, 0.0])
    mujoco.mjv_initGeom(geom, geom_type, size, end, np.eye(3).ravel(), color)
    if geom_type != mujoco.mjtGeom.mjGEOM_SPHERE:
        mujoco.mjv_connector(geom, geom_type, width, start, end)
    geom.emission = glow
    scene.ngeom += 1
