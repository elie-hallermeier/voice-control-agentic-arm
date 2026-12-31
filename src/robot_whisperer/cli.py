import argparse
import logging
import os
import signal
import sys
import threading
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import FrameType

from robot_whisperer.config import load_config


def install_shutdown_handlers(stop_event: threading.Event) -> None:
    """Ctrl+C and SIGTERM shut the app down cleanly, even if SIGINT was inherited as ignored.
    A second Ctrl+C quits at once, for when the app is stuck starting up."""

    def request_shutdown(signum: int, frame: FrameType | None) -> None:
        if stop_event.is_set():
            raise KeyboardInterrupt
        stop_event.set()

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)


def needs_mjpython(headless: bool) -> bool:
    """MuJoCo's viewer must own the macOS main thread, which only its mjpython launcher allows."""
    return sys.platform == "darwin" and not headless and "MJPYTHON_BIN" not in os.environ


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="robot-whisperer", description="Talk to a robotic turret in a MuJoCo simulation."
    )
    parser.add_argument("command", nargs="?", choices=["run", "eval"], default="run")
    parser.add_argument("--text", action="store_true", help="type commands instead of speaking")
    parser.add_argument("--headless", action="store_true", help="no 3D viewer")
    parser.add_argument("--model", help="Ollama model, e.g. qwen3.5:4b-mlx")
    parser.add_argument("--no-rerun", action="store_true", help="don't open the Rerun dashboard")
    parser.add_argument("--no-sound", action="store_true", help="no motor and gunshot sounds")
    parser.add_argument("--no-voice", action="store_true", help="the turret doesn't talk back")
    parser.add_argument(
        "--config", type=Path, help="settings file (default: ./robot_whisperer.toml)"
    )
    options = parser.parse_args(arguments)

    try:
        config = load_config(options.config)
    except (OSError, ValueError) as error:  # missing file, unreadable TOML, unknown setting
        print(f"robot-whisperer: bad settings file: {error}", file=sys.stderr)
        return 1
    if options.model:
        config = replace(config, agent=replace(config.agent, model=options.model))
    if options.no_rerun:
        config = replace(config, rerun=False)
    if options.no_sound:
        config = replace(config, sound=False)
    if options.no_voice:
        config = replace(config, voice=False)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if options.command == "eval":
        from robot_whisperer.eval import run_eval_command

        return run_eval_command(config.agent)

    if needs_mjpython(options.headless):
        mjpython = Path(sys.executable).with_name("mjpython")
        os.execv(mjpython, [str(mjpython), "-m", "robot_whisperer", *arguments])

    from robot_whisperer.app import run

    stop_event = threading.Event()
    install_shutdown_handlers(stop_event)
    try:
        return run(config, text_mode=options.text, headless=options.headless, stop_event=stop_event)
    except KeyboardInterrupt:
        return 130
