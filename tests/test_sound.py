import numpy as np
import pytest

from robot_whisperer.sound import SAMPLE_RATE, SoundEffects, gunshot, steel_ring


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples**2)))


def dominant_frequency(samples: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(samples))
    return float(np.fft.rfftfreq(samples.size, 1 / SAMPLE_RATE)[np.argmax(spectrum)])


def test_gunshot_is_loud_then_fades() -> None:
    shot = gunshot()
    assert shot.dtype == np.float32
    assert np.abs(shot).max() <= 1.0
    assert np.abs(shot[: SAMPLE_RATE // 20]).max() > 0.5
    assert rms(shot[-SAMPLE_RATE // 10 :]) < 0.02


def test_steel_ring_rings_then_fades() -> None:
    ring = steel_ring()
    assert rms(ring[: SAMPLE_RATE // 10]) > 10 * rms(ring[-SAMPLE_RATE // 10 :])
    assert 500 < dominant_frequency(ring) < 3000


def test_motor_is_silent_when_still_and_rises_with_speed() -> None:
    sound = SoundEffects(enabled=False)
    assert rms(sound.render(4096)) < 1e-4
    sound.motor(0.5)
    sound.render(4096)
    slow = sound.render(8192)
    sound.motor(3.0)
    sound.render(4096)
    fast = sound.render(8192)
    assert rms(slow) > 0.005
    assert rms(fast) > rms(slow)
    assert dominant_frequency(fast) > dominant_frequency(slow)


def test_one_shot_sounds_mix_in_and_finish() -> None:
    sound = SoundEffects(enabled=False)
    sound.shot()
    sound.hit()
    first = sound.render(2048)
    assert np.abs(first).max() > 0.3
    sound.render(SAMPLE_RATE * 2)
    assert rms(sound.render(4096)) < 1e-4


def test_missing_audio_device_is_not_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    import sounddevice

    def no_device(**kwargs: object) -> None:
        raise sounddevice.PortAudioError("no default output device")

    monkeypatch.setattr(sounddevice, "OutputStream", no_device)
    sound = SoundEffects(enabled=True)
    sound.shot()
    sound.close()


def test_motor_is_a_low_hum_even_at_full_speed() -> None:
    sound = SoundEffects(enabled=False)
    sound.motor(10.0)
    sound.render(4096)
    assert dominant_frequency(sound.render(16384)) < 150
