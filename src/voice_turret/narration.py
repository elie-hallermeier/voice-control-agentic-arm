"""What the turret says back. The readback and outcome are built from the actual tool calls and
results, never written by the LLM, so what it says always matches what it did. The LLM's own words
are only used to answer questions or ask what you meant.

Nothing here may contain a stop phrase: the microphone hears the turret, and a stop is always
obeyed."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from voice_turret.agent import TurnResult


def readback(calls: Sequence[tuple[str, Mapping[str, Any]]]) -> str:
    """One sentence saying what the turret is about to do, e.g. "Aiming at red, firing."."""
    sentence = ", ".join(_phrase(name, arguments) for name, arguments in calls)
    return f"{sentence[:1].upper()}{sentence[1:]}."


def outcome(result: TurnResult) -> str | None:
    """What happened, worth saying out loud; None when the readback already said it all."""
    if result.aborted:
        return None
    if not result.calls:
        reply = result.reply.strip()
        return None if reply.rstrip(".!").lower() in ("", "ignored") else reply
    sentences = []
    for call in result.calls:
        if call.text.startswith("skipped"):
            continue
        if not call.ok:
            sentences.append(_problem(call.text.removeprefix("error: ")))
        elif call.name == "fire":
            sentences.append(_shot(call.text))
        elif "(clamped to limits)" in call.text:
            sentences.append("That's as far as it tilts.")
        elif down := re.search(r"\((\w+) is already down\)", call.text):
            sentences.append(f"{down.group(1).capitalize()} is already down.")
    return " ".join(sentences) or None


def _phrase(name: str, arguments: Mapping[str, Any]) -> str:
    right = _whole_degrees(arguments.get("right_deg", 0))
    up = _whole_degrees(arguments.get("up_deg", 0))
    if name in ("move_by", "move_to") and (right is None or up is None):
        return "moving"
    if name == "move_by":
        if right and up:
            return f"turning {_side(right)} {abs(right)} and {_lift(up)} {_degrees(up)}"
        if up:
            return f"tilting {_lift(up)} {_degrees(up)}"
        return f"turning {_side(right)} {_degrees(right)}" if right else "holding"
    if name == "move_to":
        if right and up:
            return f"pointing {_side(right)} {abs(right)} and {_lift(up)} {_degrees(up)}"
        if right:
            return f"pointing {_side(right)} {_degrees(right)}"
        return f"pointing {_lift(up)} {_degrees(up)}" if up else "centering"
    if name == "aim_at_target":
        return f"aiming at {arguments.get('target', 'the target')}"
    if name == "fire":
        return "firing"
    if name == "reset_targets":
        return "resetting the targets"
    return name.replace("_", " ")


def _whole_degrees(value: Any) -> int | None:
    try:
        return round(float(value))
    except (TypeError, ValueError):
        return None


def _side(right: int) -> str:
    return "right" if right > 0 else "left"


def _lift(up: int) -> str:
    return "up" if up > 0 else "down"


def _degrees(value: int) -> str:
    return f"{abs(value)} degree{'' if abs(value) == 1 else 's'}"


def _shot(text: str) -> str:
    if text.startswith("hit "):
        return f"Hit {text.removeprefix('hit ')}."
    if passed := re.search(r"passed ([\d.]+) m from (\w+)", text):
        centimeters = round(float(passed.group(1)) * 100)
        return f"Missed, {centimeters} centimeters from {passed.group(2)}."
    return "Missed."


def _problem(error: str) -> str:
    if error.startswith("e-stop engaged"):
        return "The emergency lock is on."
    if unknown := re.search(r"unknown target '([^']*)'", error):
        return f"There's no {unknown.group(1)} target."
    if out_of_range := re.match(r"(\w+) is out of range", error):
        return f"{out_of_range.group(1).capitalize()} is out of range."
    if error.startswith("shot limit reached"):
        return "That's the shot limit for one command."
    if "did not settle" in error:
        return "The turret didn't get there in time."
    if error.startswith("invalid arguments"):
        return "I didn't catch the amounts."
    if error.startswith("unknown tool"):
        return "I can't do that."
    return "Something went wrong."
