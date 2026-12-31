"""Ears: microphone → speech-to-text → utterances for the brain.

Stop phrases are handled here, before any LLM sees the words, so stopping never depends on it."""

import logging
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TextIO

from robot_whisperer.config import SpeechConfig

log = logging.getLogger(__name__)

STOP_PHRASE = re.compile(r"\b(stop|freeze|halt|abort|cease\s+fire)\b", re.IGNORECASE)
NEGATION_BEFORE = re.compile(r"\b(don'?t|do\s+not|never)\s+$", re.IGNORECASE)
FILLER_WORDS = frozenset(
    {"um", "uh", "uhm", "hmm", "mm", "ah", "er", "oh", "okay", "ok", "no", "yeah", "yes"}
    | {"please", "now", "turret", "hey", "so", "well", "and", "the"}
)
MIC_HELP = (
    "Allow microphone access for your terminal in System Settings > Privacy & Security > "
    "Microphone, or run with --text to type commands instead."
)


@dataclass(frozen=True)
class Utterance:
    """What was said, when the speaker stopped talking, and when the words reached us
    (perf_counter seconds; the gap is voice-activity detection plus transcription)."""

    text: str
    ended_at: float
    heard_at: float


class SpeechUnavailable(RuntimeError):
    pass


def is_filler(text: str) -> bool:
    return all(word in FILLER_WORDS for word in re.findall(r"[a-z']+", text.lower()))


def split_stop(text: str) -> tuple[bool, str]:
    """Whether the words ask to stop, and what is left for the brain ("" if nothing useful).
    Only words after the last stop survive: "go left, stop" cancels the move."""
    text = text.strip()
    stops = [m for m in STOP_PHRASE.finditer(text) if not NEGATION_BEFORE.search(text[: m.start()])]
    if not stops:
        return False, text
    remainder = text[stops[-1].end() :].strip(" ,.!?;:-")
    return True, "" if is_filler(remainder) else remainder


class UtteranceQueue:
    """Utterances waiting for the brain. A batch counts as in progress until task_done()."""

    def __init__(self) -> None:
        self._utterances: list[Utterance] = []
        self._in_progress = False
        self._changed = threading.Condition()

    def put(self, utterance: Utterance) -> None:
        with self._changed:
            self._utterances.append(utterance)
            self._changed.notify_all()

    def get_batch(self, timeout: float) -> Utterance | None:
        """Everything said since the last batch, joined in order; None if nothing within timeout."""
        with self._changed:
            if not self._changed.wait_for(lambda: self._utterances, timeout):
                return None
            batch, self._utterances = self._utterances, []
            self._in_progress = True
        return Utterance(". ".join(u.text for u in batch), batch[-1].ended_at, batch[-1].heard_at)

    def task_done(self) -> None:
        with self._changed:
            self._in_progress = False
            self._changed.notify_all()

    def busy(self) -> bool:
        with self._changed:
            return self._in_progress

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        with self._changed:
            return self._changed.wait_for(
                lambda: not self._utterances and not self._in_progress, timeout
            )

    def has_pending(self) -> bool:
        with self._changed:
            return bool(self._utterances)

    def clear(self) -> None:
        with self._changed:
            self._utterances.clear()


def route_heard_text(
    text: str, queue: UtteranceQueue, on_stop: Callable[[], None], ended_at: float | None = None
) -> None:
    if is_filler(text):
        return
    stop, remainder = split_stop(text)
    if stop:
        on_stop()
    if remainder:
        heard_at = time.perf_counter()
        queue.put(Utterance(remainder, heard_at if ended_at is None else ended_at, heard_at))


class Ears:
    def __init__(
        self,
        config: SpeechConfig,
        queue: UtteranceQueue,
        on_stop: Callable[[], None],
        on_caption: Callable[[str], None],
        *,
        transcriber_factory: Callable[[SpeechConfig], Any] | None = None,
        heard_while_speaking: Callable[[float, float], bool] = lambda started, ended: False,
    ) -> None:
        self._config = config
        self._queue = queue
        self._on_stop = on_stop
        self._on_caption = on_caption
        self._transcriber_factory = transcriber_factory or _moonshine_microphone
        self._heard_while_speaking = heard_while_speaking
        self._transcriber: Any = None
        self._listening_since = 0.0
        self._muted = False

    def start(self) -> None:
        """Load the speech model (downloaded on first run) and start listening."""
        try:
            transcriber = self._transcriber_factory(self._config)
            transcriber.on_text(self._on_caption).on_line(self._on_line)
            transcriber.on_error(lambda error: log.warning("speech recognition error: %s", error))
            transcriber.load()
            transcriber.set_keyterms(list(self._config.keyterms))
            self._listening_since = time.perf_counter()
            transcriber.start()
        except Exception as error:
            raise SpeechUnavailable(
                f"Speech recognition could not start ({error}). {MIC_HELP}"
            ) from error
        self._transcriber = transcriber

    def handle_line(self, text: str, ended_at: float | None = None) -> None:
        route_heard_text(text, self._queue, self._on_stop, ended_at)

    def _on_line(self, line: Any) -> None:
        # Line times count from when the microphone started, so they give the moment speech ended.
        ended_at = self._listening_since + line.start_time + line.duration
        if self._heard_while_speaking(ended_at - line.duration, ended_at):
            # Most likely the turret's own voice. It never says a stop phrase, so a stop is yours.
            if split_stop(line.text)[0]:
                self._on_stop()
            return
        self.handle_line(line.text, ended_at)

    def toggle_mute(self) -> bool:
        self._muted = not self._muted
        self._transcriber.mute(self._muted)
        return self._muted

    def close(self) -> None:
        if self._transcriber is not None:
            self._transcriber.close()


def read_text_commands(
    queue: UtteranceQueue,
    on_stop: Callable[[], None],
    stop_event: threading.Event,
    stream: TextIO = sys.stdin,
) -> None:
    """Typed commands, one per line, through the same path as speech. Returns at end of input."""
    for line in stream:
        if stop_event.is_set():
            return
        route_heard_text(line, queue, on_stop)


def _moonshine_microphone(config: SpeechConfig) -> Any:
    import moonshine_voice

    if _microphone_is_silent(config.device):
        raise SpeechUnavailable(
            "the microphone delivers only silence, which is what macOS does when access is denied"
        )
    microphone = (
        moonshine_voice.MicTranscriber()
        .language("en")
        .model_arch(moonshine_voice.string_to_model_arch(config.model_arch))
        .options({"vad_threshold": config.vad_threshold})
    )
    if config.device is not None:
        microphone.device(config.device)
    return microphone


def _microphone_is_silent(device: str | None) -> bool:
    """A real microphone always picks up some noise; exact zeros mean the OS is blocking it."""
    import numpy as np
    import sounddevice

    recording = sounddevice.rec(8000, samplerate=16000, channels=1, dtype="float32", device=device)
    sounddevice.wait()
    return not np.any(recording)
