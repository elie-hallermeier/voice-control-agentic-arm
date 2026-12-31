from pathlib import Path

import pytest

from robot_whisperer.config import ConfigError, load_config


def test_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(None)
    assert config.agent.model == "gemma4:26b-nvfp4"
    assert config.turret.speeds_deg_s["normal"] == 90.0
    assert config.rerun is True
    assert config.sound is True
    assert config.voice is True


def test_toml_overrides(tmp_path: Path) -> None:
    path = tmp_path / "custom.toml"
    path.write_text('rerun = false\n[agent]\nmodel = "x"\n')
    config = load_config(path)
    assert config.agent.model == "x"
    assert config.rerun is False
    assert config.agent.host == "http://localhost:11434"


def test_unknown_key_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('[agent]\nmodle = "x"\n')
    with pytest.raises(ConfigError, match=r"agent\.modle"):
        load_config(path)


def test_repo_settings_file_loads() -> None:
    config = load_config(Path(__file__).parent.parent / "robot_whisperer.toml")
    assert config.speech.model_arch == "medium-streaming"
