import tomllib
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

DEFAULT_SETTINGS_FILE = Path("robot_whisperer.toml")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class TurretConfig:
    speeds_deg_s: dict[str, float] = field(
        default_factory=lambda: {"slow": 30.0, "normal": 90.0, "fast": 180.0}
    )
    max_acc_deg_s2: float = 360.0
    settle_tolerance_deg: float = 0.5
    muzzle_speed: float = 40.0
    fire_cooldown_s: float = 0.3
    max_shots_per_turn: int = 5
    move_timeout_s: float = 8.0
    shot_timeout_s: float = 3.0


@dataclass(frozen=True)
class AgentConfig:
    model: str = "gemma4:26b-nvfp4"
    host: str = "http://localhost:11434"
    keep_alive: str = "30m"
    memory_turns: int = 3
    follow_up_s: float = 10.0  # after the turret replies or acts, the next words can't be ignored
    max_iterations: int = 4
    request_timeout_s: float = 120.0


@dataclass(frozen=True)
class SpeechConfig:
    model_arch: str = "medium-streaming"
    device: str | None = None
    vad_threshold: float = 0.5
    keyterms: tuple[str, ...] = (
        "turret", "fire", "shoot", "red", "green", "blue", "yellow",
        "left", "right", "up", "down", "center", "reset",
    )  # fmt: skip


@dataclass(frozen=True)
class Config:
    turret: TurretConfig = field(default_factory=TurretConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    rerun: bool = True
    sound: bool = True
    voice: bool = True


def load_config(path: Path | None = None) -> Config:
    """Defaults, overridden by `path`, or by ./robot_whisperer.toml when no path is given."""
    if path is None:
        if not DEFAULT_SETTINGS_FILE.exists():
            return Config()
        path = DEFAULT_SETTINGS_FILE
    with path.open("rb") as settings_file:
        settings = tomllib.load(settings_file)
    return _override(Config(), settings, prefix="")


def _override[T: DataclassInstance](defaults: T, settings: dict[str, Any], prefix: str) -> T:
    known_names = {setting.name for setting in fields(defaults)}
    changes: dict[str, Any] = {}
    for name, value in settings.items():
        if name not in known_names:
            raise ConfigError(f"unknown setting {prefix}{name}")
        current = getattr(defaults, name)
        if is_dataclass(current) and not isinstance(current, type):
            changes[name] = _override(current, value, prefix=f"{prefix}{name}.")
        elif isinstance(current, dict):
            changes[name] = {**current, **value}
        elif isinstance(current, tuple):
            changes[name] = tuple(value)
        else:
            changes[name] = value
    return replace(defaults, **changes)
