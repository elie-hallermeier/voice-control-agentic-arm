"""The turret's voice: short sentences spoken with the Mac's built-in `say`, one at a time on their
own thread. It remembers when it was talking so the microphone can tell its own words from yours."""

import logging
import math
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable

log = logging.getLogger("robot_whisperer")

ECHO_TAIL_S = 0.4  # how long after the turret stops talking its words can still reach the mic
WORDS_PER_MINUTE = 200


class Voice:
    def __init__(self, enabled: bool, speak: Callable[[str], None] | None = None) -> None:
        if enabled and speak is None and shutil.which("say") is None:
            log.warning("no 'say' command on this system; the turret will only show its messages")
            enabled = False
        self._speak = speak or _say_out_loud
        self._waiting: deque[str] = deque(maxlen=2)  # falling behind drops the oldest line
        self._changed = threading.Condition()
        self._speaking_since: float | None = None
        self._spoke: deque[tuple[float, float]] = deque(maxlen=10)
        self._enabled = enabled
        if enabled:
            threading.Thread(target=self._run, name="voice", daemon=True).start()

    def say(self, text: str) -> None:
        if self._enabled:
            with self._changed:
                self._waiting.append(text)
                self._changed.notify_all()

    def heard_while_speaking(self, started_at: float, ended_at: float) -> bool:
        """Whether sound heard between these perf_counter times overlaps the turret talking."""
        with self._changed:
            windows = list(self._spoke)
            if self._speaking_since is not None:
                windows.append((self._speaking_since, math.inf))
        return any(started_at < end + ECHO_TAIL_S and ended_at > start for start, end in windows)

    def _run(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._waiting)
                text = self._waiting.popleft()
                self._speaking_since = time.perf_counter()
            try:
                self._speak(text)
            except Exception as error:  # a broken voice must not take the turret down
                log.warning("could not speak: %s", error)
            finally:
                with self._changed:
                    self._spoke.append((self._speaking_since, time.perf_counter()))
                    self._speaking_since = None


def _say_out_loud(text: str) -> None:
    subprocess.run(["say", "-r", str(WORDS_PER_MINUTE), text], check=False)
