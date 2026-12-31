"""Turret sounds, synthesized in code so there are no audio files: a servo whine that follows the
turret's speed, a gunshot, and the ring of a steel plate when it's hit."""

import logging
import threading
from typing import Any

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger("robot_whisperer")

SAMPLE_RATE = 44_100
MOTOR_FULL_SPEED = 1.6  # rad/s: the whine is at full pitch and volume at the normal turn speed
MOTOR_VOLUME = 0.12

Samples = NDArray[np.float32]


def gunshot() -> Samples:
    """A sharp crack, a low boom, a rumble of debris and one echo off the range."""
    t = np.arange(int(0.7 * SAMPLE_RATE)) / SAMPLE_RATE
    noise = np.random.default_rng(7).uniform(-1, 1, t.size)
    crack = noise * np.exp(-t / 0.006)
    boom = np.sin(2 * np.pi * 55 * t) * np.exp(-t / 0.12)
    rumble = 4 * np.convolve(noise, np.ones(40) / 40, mode="same") * np.exp(-t / 0.15)
    shot = crack + boom + rumble
    echo_delay = int(0.11 * SAMPLE_RATE)
    shot[echo_delay:] += 0.3 * shot[:-echo_delay]
    return _normalized(shot, peak=0.8)


def steel_ring() -> Samples:
    """A struck steel plate: a few inharmonic partials, the higher ones dying faster."""
    t = np.arange(int(0.9 * SAMPLE_RATE)) / SAMPLE_RATE
    partials = [(830, 1.0, 0.35), (1290, 0.6, 0.22), (2140, 0.35, 0.14), (3020, 0.2, 0.09)]
    ring = sum(
        amplitude * np.sin(2 * np.pi * frequency * t) * np.exp(-t / decay)
        for frequency, amplitude, decay in partials
    )
    return _normalized(np.asarray(ring), peak=0.5)


def _normalized(samples: NDArray[np.float64], peak: float) -> Samples:
    scaled: Samples = (samples * (peak / np.abs(samples).max())).astype(np.float32)
    return scaled


class SoundEffects:
    """Mixes one-shot sounds over the motor whine. Other threads call shot(), hit() and motor();
    the audio device's thread pulls samples through render()."""

    def __init__(self, enabled: bool) -> None:
        self._lock = threading.Lock()
        self._gunshot = gunshot()
        self._steel_ring = steel_ring()
        self._playing: list[tuple[Samples, int]] = []
        self._motor_speed = 0.0
        self._motor_level = 0.0
        self._motor_phase = 0.0
        self._stream: Any = None
        if enabled:
            try:
                import sounddevice

                self._stream = sounddevice.OutputStream(
                    samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=self._callback
                )
                self._stream.start()
            except Exception as error:  # no audio device: carry on silently
                log.warning("sound unavailable, continuing without it: %s", error)
                self._stream = None

    def shot(self) -> None:
        with self._lock:
            self._playing.append((self._gunshot, 0))

    def hit(self) -> None:
        with self._lock:
            self._playing.append((self._steel_ring, 0))

    def motor(self, speed: float) -> None:
        """How fast the turret is turning, in rad/s; 0 when still."""
        with self._lock:
            self._motor_speed = speed

    def render(self, frames: int) -> Samples:
        """The next `frames` samples of everything playing."""
        with self._lock:
            out = self._motor_whine(frames)
            still_playing = []
            for samples, position in self._playing:
                chunk = samples[position : position + frames]
                out[: chunk.size] += chunk
                if position + frames < samples.size:
                    still_playing.append((samples, position + frames))
            self._playing = still_playing
        return np.clip(out, -1.0, 1.0)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()

    def _motor_whine(self, frames: int) -> Samples:
        target = min(self._motor_speed / MOTOR_FULL_SPEED, 1.0)
        # Ramp from the last level to the new one across the block, so changes never click.
        level = np.linspace(self._motor_level, target, frames, endpoint=False)
        self._motor_level = target
        # A low motor hum; the overtones keep it audible on laptop speakers, which drop deep bass.
        frequency = 45 + 75 * level
        phase = self._motor_phase + np.cumsum(2 * np.pi * frequency / SAMPLE_RATE)
        self._motor_phase = float(phase[-1] % (2 * np.pi))
        buzz = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
        return (MOTOR_VOLUME * level * buzz).astype(np.float32)

    def _callback(self, outdata: Any, frames: int, time: Any, status: Any) -> None:
        outdata[:, 0] = self.render(frames)
