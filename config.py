"""YAML configuration system.

Every entry point (preprocess / train / inference) is driven by a single YAML file.
Configs support single-level inheritance through a top-level ``_base_`` key, and any
value can be overridden from the command line::

    python -m geom_diffusion.train --config geom_diffusion/configs/default.yaml \
        --set training.batch_size=16 model.d_model=512 rollout.steps=8
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from typing import Any, Dict, Iterable, List, Optional

import yaml


class Config(dict):
    """A dict that also supports attribute access, recursively."""

    def __init__(self, mapping: Optional[Dict[str, Any]] = None):
        super().__init__()
        for key, value in (mapping or {}).items():
            self[key] = value

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, _wrap(value))

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover - attribute protocol
            raise AttributeError(key) from exc

    def __delattr__(self, key: str) -> None:
        try:
            del self[key]
        except KeyError as exc:  # pragma: no cover - attribute protocol
            raise AttributeError(key) from exc

    def get_path(self, dotted: str, default: Any = None) -> Any:
        """Look up ``a.b.c`` style keys, returning ``default`` when absent."""
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, dotted: str, value: Any) -> None:
        """Assign ``a.b.c`` style keys, creating intermediate sections."""
        parts = dotted.split(".")
        node: Config = self
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = Config()
            node = node[part]
        node[parts[-1]] = value

    def to_dict(self) -> Dict[str, Any]:
        return _unwrap(self)

    def copy(self) -> "Config":  # type: ignore[override]
        return Config(copy.deepcopy(self.to_dict()))

    def dump(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False, default_flow_style=False)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return json.dumps(self.to_dict(), indent=2, default=str)


def _wrap(value: Any) -> Any:
    if isinstance(value, Config):
        return value
    if isinstance(value, dict):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def _unwrap(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _unwrap(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_unwrap(item) for item in value]
    return value


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _parse_scalar(text: str) -> Any:
    """Interpret a CLI override value using YAML rules (so ``true``/``3``/``[1,2]`` work)."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def load_config(path: str, overrides: Optional[Iterable[str]] = None) -> Config:
    """Load a YAML config, resolving ``_base_`` inheritance and CLI overrides.

    ``_base_`` may be a single path or a list of paths, each relative to the file that
    declares it. Later bases win over earlier ones; the declaring file wins over all.
    """
    resolved = _load_with_bases(path, seen=set())
    config = Config(resolved)
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Override {override!r} is not of the form key.path=value")
        key, _, raw_value = override.partition("=")
        config.set_path(key.strip(), _parse_scalar(raw_value.strip()))
    config.set_path("_config_path", os.path.abspath(path))
    return config


def _load_with_bases(path: str, seen: set) -> Dict[str, Any]:
    absolute = os.path.abspath(path)
    if absolute in seen:
        raise ValueError(f"Circular _base_ inheritance detected at {absolute}")
    seen.add(absolute)

    with open(absolute) as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config {absolute} must contain a mapping at the top level")

    bases = raw.pop("_base_", None)
    if bases is None:
        return raw
    if isinstance(bases, str):
        bases = [bases]

    merged: Dict[str, Any] = {}
    for base in bases:
        base_path = base if os.path.isabs(base) else os.path.join(os.path.dirname(absolute), base)
        merged = _deep_merge(merged, _load_with_bases(base_path, seen))
    return _deep_merge(merged, raw)


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach the shared ``--config`` / ``--set`` arguments to a parser."""
    default_config = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "default.yaml")
    parser.add_argument("--config", type=str, default=default_config, help="Path to a YAML config file.")
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        default=[],
        metavar="KEY.PATH=VALUE",
        help="Dotted-key overrides applied on top of the YAML file.",
    )
    return parser


def config_from_args(argv: Optional[List[str]] = None, parser: Optional[argparse.ArgumentParser] = None) -> Config:
    parser = parser or argparse.ArgumentParser()
    add_config_args(parser)
    args = parser.parse_args(argv)
    return load_config(args.config, args.overrides)
