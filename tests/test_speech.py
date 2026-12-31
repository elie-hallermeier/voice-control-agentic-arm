import io
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robot_whisperer.config import SpeechConfig
from robot_whisperer.speech import (
    Ears,
    SpeechUnavailable,
    Utterance,
    UtteranceQueue,
    is_filler,
    read_text_commands,
    split_stop,
)


class FakeMic:
    """Mimics moonshine_voice.MicTranscriber's chainable API."""

    def __init__(self, fail_on_start: bool = False) -> None:
        self.fail_on_start = fail_on_start
        self.callbacks: dict[str, Any] = {}
        self.keyterms: list[str] | None = None
        self.muted = False
        self.closed = False

    def on_text(self, callback: Any) -> "FakeMic":
        self.callbacks["text"] = callback
        return self

    def on_line(self, callback: Any) -> "FakeMic":
        self.callbacks["line"] = callback
        return self

    def on_error(self, callback: Any) -> "FakeMic":
        self.callbacks["error"] = callback
        return self

    def load(self) -> "FakeMic":
        return self

    def set_keyterms(self, keyterms: list[str]) -> None:
        self.keyterms = keyterms

    def start(self) -> "FakeMic":
        if self.fail_on_start:
            raise OSError("Error querying device -1")
        return self

    def mute(self, muted: bool = True) -> "FakeMic":
        self.muted = muted
        return self

    def close(self) -> None:
        self.closed = True


def make_ears(mic: FakeMic, queue: UtteranceQueue, stops: list[int], captions: list[str]) -> Ears:
    return Ears(
        SpeechConfig(),
        queue,
        on_stop=lambda: stops.append(1),
        on_caption=captions.append,
        transcriber_factory=lambda config: mic,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Stop!", (True, "")),
        ("No, stop.", (True, "")),
        ("turret freeze", (True, "")),
        ("cease fire", (True, "")),
        ("Please stop now.", (True, "")),
        ("stop, go left instead", (True, "go left instead")),
        ("don't stop", (False, "don't stop")),
        ("go right a bit", (False, "go right a bit")),
        ("shoot the red one, stop!", (True, "")),
        ("go left, stop", (True, "")),
        ("go left, no stop, go right", (True, "go right")),
        ("don't stop... no wait, stop!", (True, "")),
    ],
)
def test_split_stop(text: str, expected: tuple[bool, str]) -> None:
    assert split_stop(text) == expected


def test_is_filler() -> None:
    assert is_filler("um")
    assert is_filler("uh, okay")
    assert is_filler("")
    assert not is_filler("fire")


def test_queue_combines_pending() -> None:
    queue = UtteranceQueue()
    queue.put(Utterance("go left", 1.0, 1.2))
    queue.put(Utterance("and fire", 2.0, 2.3))
    assert queue.get_batch(timeout=0.1) == Utterance("go left. and fire", 2.0, 2.3)
    assert not queue.has_pending()
    assert queue.get_batch(timeout=0.01) is None


def test_handle_line_routes() -> None:
    queue, stops = UtteranceQueue(), []
    ears = make_ears(FakeMic(), queue, stops, [])
    ears.handle_line("stop, go left")
    ears.handle_line("um")
    assert stops == [1]
    batch = queue.get_batch(timeout=0.01)
    assert batch is not None
    assert batch.text == "go left"
    assert not queue.has_pending()


def test_start_wires_the_microphone() -> None:
    mic, queue, captions = FakeMic(), UtteranceQueue(), []
    ears = make_ears(mic, queue, [], captions)
    ears.start()
    assert mic.keyterms == list(SpeechConfig().keyterms)
    mic.callbacks["text"]("go le")
    mic.callbacks["line"](SimpleNamespace(text="go left", start_time=0.0, duration=0.4))
    assert captions == ["go le"]
    batch = queue.get_batch(timeout=0.01)
    assert batch is not None
    assert batch.text == "go left"
    assert ears.toggle_mute() is True
    assert mic.muted is True
    ears.close()
    assert mic.closed


def test_mic_failure_raises_speech_unavailable() -> None:
    ears = make_ears(FakeMic(fail_on_start=True), UtteranceQueue(), [], [])
    with pytest.raises(SpeechUnavailable) as error:
        ears.start()
    assert "System Settings > Privacy & Security > Microphone" in str(error.value)
    assert "--text" in str(error.value)


def test_text_commands() -> None:
    queue, stops = UtteranceQueue(), []
    stream = io.StringIO("go left\nstop\n\num\n")
    read_text_commands(queue, lambda: stops.append(1), threading.Event(), stream)
    batch = queue.get_batch(timeout=0.01)
    assert batch is not None
    assert batch.text == "go left"
    assert stops == [1]


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "darwin", reason="uses the macOS say command")
def test_moonshine_transcribes_say_wav(tmp_path: Path) -> None:
    import moonshine_voice

    wav = tmp_path / "command.wav"
    say = ["say", "-v", "Samantha", "-o", str(wav), "--data-format=LEI16@16000"]
    subprocess.run([*say, "go right a bit and up"], check=True)
    config = SpeechConfig()
    model_arch = moonshine_voice.string_to_model_arch(config.model_arch)
    model_path, model_arch = moonshine_voice.get_model_for_language("en", model_arch)
    transcriber = moonshine_voice.Transcriber(model_path=model_path, model_arch=model_arch)
    transcriber.set_keyterms(list(config.keyterms))
    audio, rate = moonshine_voice.load_wav_file(str(wav))
    padded = [0.0] * (rate // 2) + list(audio) + [0.0] * rate
    lines = transcriber.transcribe_without_streaming(padded, rate).lines
    transcriber.close()
    text = " ".join(line.text for line in lines).lower()
    assert "right" in text
    assert "up" in text


def test_queue_tracks_work_in_progress() -> None:
    queue = UtteranceQueue()
    assert queue.wait_until_idle(timeout=0.01)
    queue.put(Utterance("fire", 1.0, 1.1))
    assert not queue.wait_until_idle(timeout=0.01)
    assert queue.get_batch(timeout=0.01) is not None
    assert queue.busy()
    assert not queue.wait_until_idle(timeout=0.01)
    queue.task_done()
    assert not queue.busy()
    assert queue.wait_until_idle(timeout=0.01)


def test_line_timing_sets_when_speech_ended() -> None:
    import time

    mic, queue = FakeMic(), UtteranceQueue()
    ears = make_ears(mic, queue, [], [])
    before = time.perf_counter()
    ears.start()
    after = time.perf_counter()
    mic.callbacks["line"](SimpleNamespace(text="go left", start_time=1.0, duration=0.5))
    utterance = queue.get_batch(timeout=0.01)
    assert utterance is not None
    assert before + 1.5 <= utterance.ended_at <= after + 1.5
    assert utterance.heard_at >= after


def test_silent_microphone_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    import sounddevice

    from robot_whisperer import speech

    monkeypatch.setattr(sounddevice, "rec", lambda frames, **kwargs: np.zeros((frames, 1)))
    monkeypatch.setattr(sounddevice, "wait", lambda: None)
    with pytest.raises(SpeechUnavailable, match="silence"):
        speech._moonshine_microphone(SpeechConfig())
    noise = np.random.default_rng(0).normal(0, 0.001, (8000, 1))
    monkeypatch.setattr(sounddevice, "rec", lambda frames, **kwargs: noise)
    assert speech._moonshine_microphone(SpeechConfig()) is not None


def test_while_the_turret_talks_only_stop_gets_through() -> None:
    mic, queue, stops = FakeMic(), UtteranceQueue(), []
    ears = Ears(
        SpeechConfig(),
        queue,
        on_stop=lambda: stops.append(1),
        on_caption=lambda text: None,
        transcriber_factory=lambda config: mic,
        heard_while_speaking=lambda started, ended: True,
    )
    ears.start()
    mic.callbacks["line"](
        SimpleNamespace(text="Turning right 15 degrees.", start_time=0.0, duration=1.0)
    )
    assert not queue.has_pending()
    mic.callbacks["line"](SimpleNamespace(text="stop!", start_time=1.0, duration=0.3))
    assert stops == [1]
