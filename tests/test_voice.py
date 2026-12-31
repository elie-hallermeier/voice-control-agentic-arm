import threading
import time

from robot_whisperer.voice import ECHO_TAIL_S, Voice


def wait_for(condition, timeout: float = 2.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.005)


def test_speaks_in_order() -> None:
    spoken: list[str] = []
    voice = Voice(enabled=True, speak=spoken.append)
    voice.say("Aiming at red, firing.")
    voice.say("Hit red.")
    wait_for(lambda: len(spoken) == 2)
    assert spoken == ["Aiming at red, firing.", "Hit red."]


def test_disabled_voice_says_nothing() -> None:
    spoken: list[str] = []
    Voice(enabled=False, speak=spoken.append).say("Hit red.")
    time.sleep(0.05)
    assert spoken == []


def test_knows_when_it_was_talking() -> None:
    def speak(text: str) -> None:
        time.sleep(0.2)

    voice = Voice(enabled=True, speak=speak)
    before = time.perf_counter()
    time.sleep(0.01)
    voice.say("Turning right 15 degrees.")
    time.sleep(0.1)
    now = time.perf_counter()
    assert voice.heard_while_speaking(now - 0.05, now)
    assert not voice.heard_while_speaking(before - 1.0, before - 0.5)
    time.sleep(0.15 + ECHO_TAIL_S + 0.05)
    later = time.perf_counter()
    assert not voice.heard_while_speaking(later - 0.01, later)


def test_only_the_latest_waiting_lines_are_kept() -> None:
    spoken: list[str] = []
    release = threading.Event()

    def speak(text: str) -> None:
        if text == "1":
            release.wait(2)
        spoken.append(text)

    voice = Voice(enabled=True, speak=speak)
    voice.say("1")
    time.sleep(0.05)
    for text in ("2", "3", "4"):
        voice.say(text)
    release.set()
    wait_for(lambda: len(spoken) == 3)
    assert spoken == ["1", "3", "4"]
