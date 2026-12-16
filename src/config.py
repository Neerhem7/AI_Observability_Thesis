"""Configuration loading and path management.

All paths in the YAML config are relative to the project root, which is
derived from this file's location. Nothing machine-specific is hardcoded.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "experiment_config.yaml"
CONFIG_ENV_VAR = "THESIS_CONFIG_PATH"

REQUIRED_SECTIONS: tuple[str, ...] = (
    "project",
    "random_seed",
    "datasets",
    "model",
    "prompts",
    "retrieval",
    "evaluation",
    "observability",
    "outputs",
)


class ConfigError(ValueError):
    """Raised when the experiment configuration is missing or invalid."""


def load_env_file(env_path: Path | None = None) -> bool:
    """Load variables from a local ``.env`` file if it exists.

    Returns True if a file was loaded. Missing files are not an error, because
    no API keys are needed for the initial setup.
    """
    from dotenv import load_dotenv

    path = env_path or PROJECT_ROOT / ".env"
    return load_dotenv(path) if path.exists() else False


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the YAML experiment configuration.

    Resolution order: explicit ``config_path`` argument, then the
    ``THESIS_CONFIG_PATH`` environment variable, then the default config.
    """
    path = Path(config_path or os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ConfigError(f"Config file {path} must contain a YAML mapping.")
    missing = [s for s in REQUIRED_SECTIONS if s not in config]
    if missing:
        raise ConfigError(f"Config file {path} is missing sections: {missing}")
    if not isinstance(config["random_seed"], int):
        raise ConfigError("random_seed must be an integer.")
    return config


def resolve_path(path: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (root / p).resolve()


def get_dataset_config(config: dict[str, Any], dataset_name: str) -> dict[str, Any]:
    """Return one dataset's config section, with its directories resolved to Paths."""
    datasets = config.get("datasets", {})
    if dataset_name not in datasets:
        raise ConfigError(
            f"Unknown dataset '{dataset_name}'. Configured: {sorted(datasets)}"
        )
    section = dict(datasets[dataset_name])
    section["raw_dir"] = resolve_path(section["raw_dir"])
    section["processed_dir"] = resolve_path(section["processed_dir"])
    return section


def get_output_dirs(config: dict[str, Any]) -> dict[str, Path]:
    """Return the output directories from the config as resolved Paths."""
    return {name: resolve_path(p) for name, p in config["outputs"].items()}


def ensure_directories(config: dict[str, Any]) -> list[Path]:
    """Create all output and dataset directories declared in the config.

    Safe to call repeatedly. Raw dataset directories are created empty but
    their contents are never modified by this project.
    """
    dirs = list(get_output_dirs(config).values())
    for name in config["datasets"]:
        ds = get_dataset_config(config, name)
        dirs.extend([ds["raw_dir"], ds["processed_dir"]])
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return dirs
