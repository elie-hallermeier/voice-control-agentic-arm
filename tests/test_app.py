import io
import logging
import threading
import time
from types import SimpleNamespace
from typing import Any

import mujoco
import pytest
from fakes import ScriptedClient, reply, tool_calls

from robot_whisperer import cli
from robot_whisperer.app import KEYS, _App, check_ollama, hud_text, make_key_handler, run
from robot_whisperer.config import Config
from robot_whisperer.driver import SimTurret
from robot_whisperer.telemetry import Telemetry

CONFIG = Config(rerun=False, sound=False, voice=False)


class DownServer:
    def list(self) -> Any:
        raise ConnectionError("Failed to connect to Ollama")


class Server:
    def __init__(self, *models: str) -> None:
        self.models = models

    def list(self) -> Any:
        return SimpleNamespace(models=[SimpleNamespace(model=name) for name in self.models])


class BlockingClient:
    """Answers the warm-up at once, then blocks like a hung model."""

    def __init__(self) -> None:
        self.calls = 0
        self.blocking = threading.Event()

    def chat(self, **kwargs: Any) -> Any:
        self.calls += 1
        if self.calls > 1:
            self.blocking.set()
            time.sleep(30)
        return reply("")


def test_check_ollama_messages() -> None:
    assert check_ollama(DownServer(), "m") == "Ollama is not running. Start it with: ollama serve"
    assert check_ollama(Server("other:1b"), "qwen3.5:4b-mlx") == (
        "Model qwen3.5:4b-mlx is not pulled. Run: ollama pull qwen3.5:4b-mlx"
    )
    assert check_ollama(Server("qwen3.5:4b-mlx"), "qwen3.5:4b-mlx") is None
    assert check_ollama(Server("gemma4:latest"), "gemma4") is None


def test_keys_avoid_viewer_shortcuts() -> None:
    shortcuts = {
        ord(row[2]) for table in (mujoco.mjVISSTRING, mujoco.mjRNDSTRING) for row in table if row[2]
    }
    reserved = shortcuts | {ord(digit) for digit in "012345"} | {256, 258, 259, 91, 93}
    reserved |= set(range(290, 295))
    assert KEYS["estop"] == 32
    assert KEYS["mute"] not in reserved
    assert KEYS["reset_targets"] not in reserved


def test_estop_key_latches_and_releases(running_turret: SimTurret) -> None:
    halts: list[int] = []
    on_key = make_key_handler(
        running_turret, lambda: halts.append(1), toggle_mute=None, telemetry=Telemetry(rerun=False)
    )
    on_key(KEYS["estop"])
    assert running_turret.state().estop
    assert halts == [1]
    on_key(KEYS["estop"])
    assert not running_turret.state().estop


def test_needs_mjpython(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MJPYTHON_BIN", raising=False)
    monkeypatch.setattr(cli.sys, "platform", "linux")
    assert not cli.needs_mjpython(headless=False)
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    assert not cli.needs_mjpython(headless=True)
    assert cli.needs_mjpython(headless=False)
    monkeypatch.setenv("MJPYTHON_BIN", "/x/mjpython")
    assert not cli.needs_mjpython(headless=False)


def test_headless_text_pipeline(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="robot_whisperer")
    client = ScriptedClient(
        reply(""), tool_calls(("aim_at_target", {"target": "red"}), ("fire", {}))
    )
    stdin = io.StringIO("shoot the red one\n")
    assert run(CONFIG, text_mode=True, headless=True, client=client, stdin=stdin) == 0
    assert "heard: shoot the red one" in caplog.text
    assert "tool: fire() -> hit red" in caplog.text
    assert "turret: Aiming at red, firing." in caplog.text
    assert "turret: Hit red." in caplog.text


def test_shutdown_while_turn_blocked() -> None:
    client, stop, exit_codes = BlockingClient(), threading.Event(), []

    def run_app() -> None:
        stdin = io.StringIO("go left\n")
        exit_codes.append(
            run(CONFIG, text_mode=True, headless=True, client=client, stdin=stdin, stop_event=stop)
        )

    runner = threading.Thread(target=run_app, daemon=True)
    runner.start()
    assert client.blocking.wait(10)
    stopping_at = time.monotonic()
    stop.set()
    runner.join(timeout=5)
    assert not runner.is_alive()
    assert time.monotonic() - stopping_at < 2
    assert exit_codes == [0]


def test_warm_up_before_listening(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="robot_whisperer")
    run(CONFIG, text_mode=True, headless=True, client=ScriptedClient(), stdin=io.StringIO(""))
    assert 0 <= caplog.text.index("model ready") < caplog.text.index("listening")


class FakeViewer:
    """Like MuJoCo's passive viewer handle: set_texts takes the same lock that lock() returns."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self._mutex = threading.Lock()
        self.user_scn = mujoco.MjvScene(model, 100)
        self.texts: Any = None
        self.syncs = 0

    def lock(self) -> threading.Lock:
        return self._mutex

    def set_texts(self, texts: Any) -> None:
        with self._mutex:
            self.texts = texts

    def sync(self) -> None:
        self.syncs += 1


def test_drawing_does_not_deadlock_the_viewer() -> None:
    app = _App(CONFIG, ScriptedClient(), threading.Event())
    viewer = FakeViewer(app.world.model)
    drawer = threading.Thread(target=app._draw, args=(viewer,), daemon=True)
    drawer.start()
    drawer.join(timeout=2)
    assert not drawer.is_alive(), "drawing deadlocked on the viewer lock"
    assert viewer.texts is not None
    assert viewer.syncs == 1
    assert viewer.user_scn.ngeom >= 2  # laser beam and its dot


def test_shutdown_signals_set_the_stop_event() -> None:
    import os
    import signal

    stop = threading.Event()
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        cli.install_shutdown_handlers(stop)
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop.wait(1)
        stop.clear()
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.wait(1)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


class BrokenModelClient:
    def chat(self, **kwargs: Any) -> Any:
        raise TimeoutError("timed out loading the model")


def test_model_that_fails_to_load_exits_with_one_line(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="robot_whisperer")
    code = run(
        CONFIG, text_mode=True, headless=True, client=BrokenModelClient(), stdin=io.StringIO("")
    )
    assert code == 1
    assert "Could not load the model" in caplog.text
    assert "listening" not in caplog.text


def test_bad_settings_file_exits_with_one_line(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--config", str(tmp_path / "missing.toml")]) == 1
    bad = tmp_path / "bad.toml"
    bad.write_text("[agent]\nmodle = 1\n")
    assert cli.main(["--config", str(bad)]) == 1
    err = capsys.readouterr().err
    assert "missing.toml" in err
    assert "agent.modle" in err


def test_stop_requested_during_startup_exits_before_listening(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="robot_whisperer")
    stop = threading.Event()

    class StoppingClient:
        def chat(self, **kwargs: Any) -> Any:
            stop.set()
            return reply("")

    code = run(
        CONFIG,
        text_mode=True,
        headless=True,
        client=StoppingClient(),
        stdin=io.StringIO(""),
        stop_event=stop,
    )
    assert code == 0
    assert "listening" not in caplog.text


def test_second_interrupt_forces_exit() -> None:
    import os
    import signal

    stop = threading.Event()
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        cli.install_shutdown_handlers(stop)
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.wait(1)
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(1)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def test_hud_text_is_plain_ascii() -> None:
    shown = hud_text("aim_at_target(target=red) → aimed at red: right 30.0°, up 1.2° …")
    assert shown.isascii()
    assert "30.0 deg" in shown


class SoundRecorder:
    def __init__(self) -> None:
        self.played: list[str] = []
        self.speeds: list[float] = []

    def shot(self) -> None:
        self.played.append("shot")

    def hit(self) -> None:
        self.played.append("hit")

    def motor(self, speed: float) -> None:
        self.speeds.append(speed)

    def close(self) -> None:
        pass


def test_sounds_follow_the_simulation() -> None:
    import math

    from robot_whisperer.world import ShotEvent

    app = _App(CONFIG, ScriptedClient(), threading.Event())
    recorder = SoundRecorder()
    app.sound = recorder
    app.world.fire()
    app.world.data.joint("pan").qvel[0] = 1.0
    hit = ShotEvent(shell=0, hit="red", closest="red", closest_distance=0.1, landing=None)
    app._play_sounds([hit])
    assert recorder.played == ["shot", "hit"]
    assert recorder.speeds[-1] == pytest.approx(1.0)
    app._play_sounds([])
    assert recorder.played == ["shot", "hit"]
    assert math.isfinite(recorder.speeds[-1])


def test_halting_says_so() -> None:
    app = _App(CONFIG, ScriptedClient(), threading.Event())
    spoken: list[str] = []
    app.voice = SimpleNamespace(say=spoken.append, heard_while_speaking=lambda s, e: False)
    app._halt()
    assert spoken == ["Holding position."]
    assert app.turret_says == "Holding position."


def test_turret_never_says_a_stop_phrase_out_loud() -> None:
    app = _App(CONFIG, ScriptedClient(), threading.Event())
    spoken: list[str] = []
    app.voice = SimpleNamespace(say=spoken.append, heard_while_speaking=lambda s, e: False)
    app._speak("Say stop and I'll halt.")
    assert spoken == []
    assert app.turret_says == "Say stop and I'll halt."
