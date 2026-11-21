"""Configuration loader for the FIIH baseline.

config.yaml next to this file is the base configuration. An optional override
file (--config, or the FIIH_CONFIG environment variable) is deep-merged on top
of it, so an override only needs to contain the keys you want to change.

    from config import get_config, config_from_args

    cfg = config_from_args(ap)          # call right after creating the parser
    ap.add_argument("--epochs", default=cfg.training.epochs, type=int)

Library modules use get_config(), which returns the same object, so changing a
value in config.yaml changes the whole pipeline without touching any code.
"""
import copy
import os
import sys
from pathlib import Path

import yaml

CONFIG_FILENAME = "config.yaml"
CONFIG_ENV_VAR = "FIIH_CONFIG"
CONFIG_CLI_FLAG = "--config"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name(CONFIG_FILENAME)

_MISSING = object()
_CONFIG = None


class Config:
    """Dict-backed configuration with attribute access and dotted-path lookup."""

    def __init__(self, data, source=None):
        if not isinstance(data, dict):
            raise TypeError(f"configuration must be a mapping, got {type(data).__name__}")
        self._data = data
        self.source = str(source) if source is not None else None

    @staticmethod
    def _wrap(value):
        if isinstance(value, dict):
            return Config(value)
        if isinstance(value, list):
            return [Config._wrap(v) for v in value]
        return value

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return Config._wrap(self._data[name])
        except KeyError:
            raise AttributeError(f"no such config key: {name!r}") from None

    def __getitem__(self, key):
        return Config._wrap(self._data[key])

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __repr__(self):
        return f"Config(source={self.source!r}, keys={list(self._data)})"

    def as_dict(self):
        """Return a plain dict copy (safe to put in a checkpoint)."""
        return copy.deepcopy(self._data)

    def get(self, path, default=_MISSING):
        """Get a value by dotted path, e.g. cfg.get('training.epochs')."""
        node = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                if default is _MISSING:
                    raise KeyError(f"no such config key: {path!r}")
                return default
            node = node[part]
        return Config._wrap(node)

    def set(self, path, value):
        """Set a value by dotted path (creates intermediate sections)."""
        parts = path.split(".")
        node = self._data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
        return self


def _read_yaml(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open() as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level of a config file must be a mapping")
    return data


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path=None):
    """Load config.yaml and merge an optional override file on top of it."""
    if not DEFAULT_CONFIG_PATH.is_file():
        raise FileNotFoundError(f"base config is missing: {DEFAULT_CONFIG_PATH}")
    base = _read_yaml(DEFAULT_CONFIG_PATH)
    if path:
        override_path = Path(path).expanduser().resolve()
        if override_path != DEFAULT_CONFIG_PATH:
            base = _deep_merge(base, _read_yaml(override_path))
            return Config(base, source=override_path)
    return Config(base, source=DEFAULT_CONFIG_PATH)


def get_config():
    """Return the process-wide config (loading config.yaml on first use)."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG


def set_config(cfg):
    """Install a config as the process-wide one. Called by the entry-point scripts."""
    global _CONFIG
    if not isinstance(cfg, Config):
        cfg = Config(cfg)
    _CONFIG = cfg
    return cfg


def config_from_args(ap=None, argv=None):
    """Add --config to *ap*, read it (or FIIH_CONFIG), install and return the config.

    Call this immediately after creating ArgumentParser, before adding the
    other arguments, so their defaults can come from the config. This only
    pre-scans the command line for --config; the real parse (and --help) is
    left to the caller's final parse_args().
    """
    if ap is None:
        import argparse
        ap = argparse.ArgumentParser(add_help=False)
    tokens = list(sys.argv[1:] if argv is None else argv)
    cli_path = None
    for i, token in enumerate(tokens):
        if token == CONFIG_CLI_FLAG and i + 1 < len(tokens):
            cli_path = tokens[i + 1]
        elif token.startswith(CONFIG_CLI_FLAG + "="):
            cli_path = token.split("=", 1)[1]
    path = cli_path or os.environ.get(CONFIG_ENV_VAR)
    if CONFIG_CLI_FLAG not in ap._option_string_actions:
        ap.add_argument(CONFIG_CLI_FLAG, default=path,
                        help="YAML config file (default: config.yaml next to the code; "
                             f"override with {CONFIG_ENV_VAR})")
    cfg = load_config(path)
    return set_config(cfg)


def require(cfg, value, flag, ap):
    """Fail with a helpful message when a required path is still unset."""
    if value is None or value == "":
        ap.error(f"set this path in config.yaml or pass {flag} on the command line")
    return value


def resolve_device(name=None):
    """Turn runtime.device ('auto' | 'cuda' | 'cpu') into a torch device string."""
    import torch

    name = str(get_config().runtime.device if name is None else name).lower()
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("runtime.device is 'cuda' but CUDA is not available")
    if name not in ("cuda", "cpu"):
        raise ValueError(f"unknown runtime.device: {name!r}")
    return name


def seed_everything(cfg=None):
    """Seed all RNGs according to runtime.* in config.yaml."""
    import random

    import numpy as np
    import torch

    cfg = cfg or get_config()
    r = cfg.runtime
    seed = r.seed
    random.seed(seed)
    if r.seed_numpy:
        np.random.seed(seed)
    torch.manual_seed(seed)
    if r.seed_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if r.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
