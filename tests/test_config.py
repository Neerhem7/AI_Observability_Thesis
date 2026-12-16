"""Tests for configuration loading and directory creation."""

from pathlib import Path

import pytest

from src.config import (
    PROJECT_ROOT,
    REQUIRED_SECTIONS,
    ConfigError,
    ensure_directories,
    get_dataset_config,
    get_output_dirs,
    load_config,
    resolve_path,
)


def test_default_config_loads_with_all_sections(project_config):
    for section in REQUIRED_SECTIONS:
        assert section in project_config
    assert isinstance(project_config["random_seed"], int)
    assert set(project_config["datasets"]) == {"qasper", "summeval", "ragtruth"}


def test_config_paths_are_relative(project_config):
    """Config must not contain machine-specific absolute paths."""
    for ds in project_config["datasets"].values():
        assert not Path(ds["raw_dir"]).is_absolute()
        assert not Path(ds["processed_dir"]).is_absolute()
    for p in project_config["outputs"].values():
        assert not Path(p).is_absolute()


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_config_missing_sections_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("project: {name: x}\n")
    with pytest.raises(ConfigError, match="missing sections"):
        load_config(bad)


def test_config_path_from_env_var(tmp_path, monkeypatch):
    bad = tmp_path / "env.yaml"
    bad.write_text("just_a_key: 1\n")
    monkeypatch.setenv("THESIS_CONFIG_PATH", str(bad))
    with pytest.raises(ConfigError):
        load_config()


def test_resolve_path_relative_to_project_root():
    assert resolve_path("data/raw") == (PROJECT_ROOT / "data" / "raw").resolve()
    assert resolve_path("/abs/path") == Path("/abs/path")


def test_get_dataset_config_unknown_dataset(project_config):
    with pytest.raises(ConfigError, match="Unknown dataset"):
        get_dataset_config(project_config, "squad")


def test_ensure_directories_creates_outputs(tmp_config):
    created = ensure_directories(tmp_config)
    assert created and all(p.is_dir() for p in created)
    for p in get_output_dirs(tmp_config).values():
        assert p.is_dir()
    # Idempotent
    ensure_directories(tmp_config)
