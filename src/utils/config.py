"""Configuration loading (YAML) with deep-merge mode overrides and portable paths."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_PATH: Path = ROOT / "config" / "config.yaml"
PHYSICS_PATH: Path = ROOT / "config" / "physics_parameters.yaml"


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {path} must contain a YAML mapping.")
    return data


def load_config(path: str | Path | None = None, mode: str | None = None) -> dict[str, Any]:
    """Load the main configuration and apply the override block of ``mode``."""
    cfg = load_yaml(path or CONFIG_PATH)
    mode = mode or os.environ.get("TYRELIFE_MODE") or cfg.get("project", {}).get("mode", "full")
    modes = cfg.pop("modes", {})
    if mode != "full":
        if mode not in modes:
            raise ValueError(f"Unknown mode '{mode}'. Available: full, {', '.join(modes)}")
        cfg = deep_merge(cfg, modes[mode])
    cfg["project"]["mode"] = mode
    return cfg


def load_physics_parameters(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or PHYSICS_PATH)


def get_path(cfg: dict, key: str) -> Path:
    """Resolve a path entry of ``cfg['paths']`` relative to the project root."""
    raw = Path(cfg["paths"][key])
    return raw if raw.is_absolute() else ROOT / raw


def artifacts_dir(cfg: dict) -> Path:
    return get_path(cfg, "artifacts_dir")


def reports_dir(cfg: dict) -> Path:
    return get_path(cfg, "reports_dir")
