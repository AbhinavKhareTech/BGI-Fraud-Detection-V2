"""Config loader with YAML + dot-path CLI overrides.

Usage:
    from bgi.config import load_config
    cfg = load_config("configs/default.yaml", overrides=["train.epochs=30"])
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _deep_update(d: dict, key_path: str, value: Any) -> None:
    """Set d['a']['b']['c'] = value given key_path='a.b.c'."""
    keys = key_path.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def _coerce(value: str) -> Any:
    """Best-effort coercion of CLI override strings to native types."""
    lower = value.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    if lower in {"null", "none", "~"}:
        return None
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load YAML config, then apply `key.path=value` overrides from the CLI."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must be key=value, got: {ov!r}")
        key, raw_val = ov.split("=", 1)
        _deep_update(cfg, key.strip(), _coerce(raw_val.strip()))
    return cfg
