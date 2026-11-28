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

from voice_turret.config import SpeechConfig

log = logging.getLogger(__name__)

STOP_PHRASE = re.compile(r"\b(stop|freeze|halt|abort|cease\s+fire)\b", re.IGNORECASE)
NEGATED_STOP = re.compile(
    r"\b(don'?t|do\s+not|never)\s+(stop|freeze|halt|abort|cease\s+fire)\b", re.IGNORECASE
)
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
    text: str
    ended_at: float


class SpeechUnavailable(RuntimeError):
    pass


def is_filler(text: str) -> bool:
    return all(word in FILLER_WORDS for word in re.findall(r"[a-z']+", text.lower()))


def split_stop(text: str) -> tuple[bool, str]:
    """Whether the words ask to stop, and what is left for the brain ("" if nothing useful)."""
    text = text.strip()
    if NEGATED_STOP.search(text) or not STOP_PHRASE.search(text):
        return False, text
    remainder = re.sub(r"\s+", " ", STOP_PHRASE.sub(" ", text)).strip(" ,.!?;:-")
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
        return Utterance(". ".join(u.text for u in batch), batch[-1].ended_at)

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


def route_heard_text(text: str, queue: UtteranceQueue, on_stop: Callable[[], None]) -> None:
    if is_filler(text):
        return
    stop, remainder = split_stop(text)
    if stop:
        on_stop()
    if remainder:
        queue.put(Utterance(remainder, time.perf_counter()))


class Ears:
    def __init__(
        self,
        config: SpeechConfig,
        queue: UtteranceQueue,
        on_stop: Callable[[], None],
        on_caption: Callable[[str], None],
        *,
        transcriber_factory: Callable[[SpeechConfig], Any] | None = None,
    ) -> None:
        self._config = config
        self._queue = queue
        self._on_stop = on_stop
        self._on_caption = on_caption
        self._transcriber_factory = transcriber_factory or _moonshine_microphone
        self._transcriber: Any = None
        self._muted = False

    def start(self) -> None:
        """Load the speech model (downloaded on first run) and start listening."""
        try:
            transcriber = self._transcriber_factory(self._config)
            transcriber.on_text(self._on_caption).on_line(lambda line: self.handle_line(line.text))
            transcriber.on_error(lambda error: log.warning("speech recognition error: %s", error))
            transcriber.load()
            transcriber.set_keyterms(list(self._config.keyterms))
            transcriber.start()
        except Exception as error:
            raise SpeechUnavailable(f"Microphone unavailable ({error}). {MIC_HELP}") from error
        self._transcriber = transcriber

    def handle_line(self, text: str) -> None:
        route_heard_text(text, self._queue, self._on_stop)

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

    microphone = (
        moonshine_voice.MicTranscriber()
        .language("en")
        .model_arch(moonshine_voice.string_to_model_arch(config.model_arch))
        .options({"vad_threshold": config.vad_threshold})
    )
    if config.device is not None:
        microphone.device(config.device)
    return microphone
