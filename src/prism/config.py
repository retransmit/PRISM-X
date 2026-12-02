"""Configuration loading.

Every module reads its settings from ``config.yaml`` at the project root rather
than hardcoding constants, so a hyperparameter changed for the report is changed
in exactly one place.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Sentinel distinguishing "no default supplied" from "default is None".
_MISSING = object()


LOCAL_CONFIG_PATH = PROJECT_ROOT / "config.local.yaml"
# Names an overlay to read instead of config.local.yaml, so a process started for a
# test or a measurement carries its own settings whatever this machine's overlay says.
LOCAL_CONFIG_VARIABLE = "PRISM_LOCAL_CONFIG"


def _local_config_path() -> Path:
    named = os.environ.get(LOCAL_CONFIG_VARIABLE, "").strip()
    return Path(named) if named else LOCAL_CONFIG_PATH


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Nested dicts merge key by key; anything else in the overlay replaces."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# PRISM__SECTION__KEY=value sets api.section.key from the environment; a _FILE suffix
# reads the value from a file (a mounted secret), which beats the plain variable.
NESTED_PREFIX = "PRISM__"
FILE_SUFFIX = "_FILE"


def _yaml_or_text(value: str) -> Any:
    """A variable's value read as YAML (false, 8, [a, b]); text when it is empty or not YAML
    on its own (a bare * starts a YAML alias)."""
    if not value.strip():
        return value
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def environment_overlay(environ: Mapping[str, str]) -> dict[str, Any]:
    """The settings the environment gives: PRISM__A__B=value as a.b (keys lower-cased,
    values read as YAML, so false is a boolean and [a, b] a list), and PRISM__A__B_FILE as
    a.b set to the file's text without its trailing newline (always text: a secret that
    looks like a number keeps its leading zeros)."""
    plain: dict[tuple[str, ...], Any] = {}
    files: dict[tuple[str, ...], Any] = {}
    for name, value in environ.items():
        if not name.startswith(NESTED_PREFIX):
            continue
        key = name[len(NESTED_PREFIX):]
        if key.endswith(FILE_SUFFIX):
            path = tuple(part.lower() for part in key[: -len(FILE_SUFFIX)].split("__") if part)
            files[path] = Path(value).read_text(encoding="utf-8").rstrip()
        else:
            path = tuple(part.lower() for part in key.split("__") if part)
            plain[path] = _yaml_or_text(value)
    overlay: dict[str, Any] = {}
    for path, value in [*plain.items(), *files.items()]:
        if not path:
            continue
        node = overlay
        for part in path[:-1]:
            node = node.setdefault(part, {})
        node[path[-1]] = value
    return overlay


@functools.lru_cache(maxsize=1)
def load_config(path: Path | None = None, local_path: Path | None = None) -> dict[str, Any]:
    """Read config.yaml once and cache it, with config.local.yaml merged over it.

    The overlay is gitignored. It is how a deployment selects the Indian track
    or another port without editing a committed file, which would leave the
    checkout dirty and block the next pull.
    """
    config_file = path or CONFIG_PATH
    if not config_file.exists():
        raise FileNotFoundError(
            f"No config.yaml at {config_file}. Expected it at the project root."
        )
    with config_file.open("r", encoding="utf-8") as fh:
        settings = yaml.safe_load(fh)
    local_file = local_path or _local_config_path()
    if local_file.exists():
        with local_file.open("r", encoding="utf-8") as fh:
            settings = _deep_merge(settings, yaml.safe_load(fh) or {})
    # The environment last: a container is configured by its variables and mounted secrets.
    return _deep_merge(settings, environment_overlay(os.environ))


# Settings a process may take from its environment, so a server started for
# a measurement or a deployment needs no configuration file of its own. An
# empty variable does not count.
ENV_OVERRIDES = {
    "track": "PRISM_TRACK",
    "api.database_url": "PRISM_DATABASE_URL",
    "live.enabled": "PRISM_LIVE",
    "worker.embedded": "PRISM_WORKER_EMBEDDED",
}

_TRUE = {"1", "true", "yes"}


def get(dotted_key: str, default: Any = _MISSING) -> Any:
    """Look up a nested setting, e.g. ``get("models.xgboost.max_depth")``.

    Raises KeyError when the key is absent and no default was supplied. A
    silent ``None`` for a missing hyperparameter is far worse than a crash.
    """
    variable = ENV_OVERRIDES.get(dotted_key)
    if variable and os.environ.get(variable):
        val = os.environ[variable]
        return val.strip() if isinstance(val, str) else val
    node: Any = load_config()
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is _MISSING:
                raise KeyError(f"Missing config key: {dotted_key!r}")
            return default
        node = node[part]
    return node


def flag(dotted_key: str) -> bool:
    """A yes-or-no setting that may arrive as text from the environment: True, "1",
    "true" and "yes" (any case) are true; anything else, "0" included, is false."""
    value = get(dotted_key)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUE


def resolve_path(value: str | Path) -> Path:
    """Turn a config-relative path into an absolute one."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_path(dotted_key: str) -> Path:
    """Look up a setting and resolve it as a project-relative path."""
    return resolve_path(get(dotted_key))


def seed() -> int:
    return int(get("seed", 42))
